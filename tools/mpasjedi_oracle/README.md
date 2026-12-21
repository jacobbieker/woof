# MPAS-JEDI 4.0.1 oracle (H0 + H0b)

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
  `-Wl,--no-as-needed -lgfortran` (libesmf.a link) and the saber library at `-O0` (see Source patches).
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
- `dump_h3.sh [ROOT] [OUT]` (H3, hex 3D-Var): runs `h3/`: `dirac_bumpcov` Diracs per variable (B = Sigma C Sigma,
  22 points each), `parameters_vbal` (BUMP calibrates a vertical balance from the ctest ensemble and writes its
  local files), Diracs through `[BUMP_VerticalBalance, StdDev]` (B = Sigma K C K^T Sigma) on t and u, and
  `3dvar_h3`: `3dvar_bumpcov` restricted to its Radiosonde, GnssroRefNCEP and SfcCorrected obs spaces, with no UFO
  filter, 2 outer loops of 10 DRPCG iterations, each loop's increment written. The 3D-Var runs twice, the first run
  writing its `.ref`. Default OUT is `ROOT/dumps/h3`; two runs give the same manifest (17 files).
- `dump_h2c.sh [ROOT] [OUT]` (H2c, hex UFO QC): runs `h2c/3dvar_h2c.yaml`, which is `3dvar_h3` with the ctest
  filters restored on Radiosonde, GnssroRefNCEP and SfcCorrected, plus a Satwind space with GFS's AMV checks. Each
  obs space's output keeps `EffectiveQC`/`EffectiveError` per outer loop. Default OUT is `ROOT/dumps/h2c`
  (9 files in the manifest).
- `dump_h2e.sh [ROOT] [OUT]` (H2e, scaled 10 m winds): runs `h2e/3dvar_h2e.yaml`, winds only (surface, sondes,
  satwinds) with `VertInterp` scaled by `wind_reduction_factor_at_10m` as its own linear operator, MPASstatic B, two
  outer loops of 10 iterations. The second run must reproduce the first's test
  channel. Default OUT is `ROOT/dumps/h2e` (8 files in the manifest).
- `dump_h6.sh [ROOT] [OUT]` (H6, hex FGAT): runs `h6/3dfgat_h6.yaml` and `h6/4dfgat_h6.yaml` (the ctests with
  each outer loop's increment written) twice: once plain, writing the reference, then with `h6/dump_traj.cc`
  preloaded, which writes every state MPAS's forecast makes (`State::toFieldSet`, binary64, read only) to
  `traj<run>.<time>.f64`. The script checks that both runs give the same test channel. Default OUT is
  `ROOT/dumps/h6` (58 files in the manifest).
- `dump_h5c.sh DATA [ROOT]` (H5c, the J-hex lane): runs `h5c/jhex.yaml`, MPAS-JEDI 3D-Var (MPASstatic B,
  Radiosonde/Aircraft VertInterp and SfcCorrected, 2 x 10 DRPCG) on a hex forecast's JEDI background on x1.40962,
  so MPAS-JEDI reads what `woof hex forecast --jedi-background` writes. DATA holds the hex inputs (init0.nc,
  mpasout.f001.nc, obs/ from `woof hex var-osse obs`); the run writes DATA/out. `tests/test_hex_var_h5c_jhex.py`
  compares hex var on the same inputs (`WOOF_MPASJEDI_H5C_DATA=DATA`).

## Reproducibility
Two `dump.sh` runs (1 MPI task, `OMP_NUM_THREADS=1`) give identical manifests (61 files, 9 tests). Raw netCDF
bytes are not stable (random `file_id` attribute), and `.run` logs hold timings, so the manifest hashes `ncdump`
text minus `file_id`/`history` for netCDF and raw bytes for the `.run.ref` text.

## What H1-H3 need
`3dvar_bumpcov`, `hofx3d` and `dirac_bumpcov` (plus `linvarcha`, `3dfgat`, `4dfgat`): all PASS.

## Source patches (H0b, `patches/`)
Applied by `build.sh` (idempotent, `git apply` in the named project) before `make`. Apache-2.0 upstream; the patches
are the only deviations from the pinned sources.
- `saber-bump-registry-no-final.patch`: `tools_linkedlist_implementation.fypp` no longer `deallocate`s the removed
  node (leaks one node per BUMP instance at process exit). Cause: this container's fckit 0.13 (the pinned 0.11 cannot
  build with oops 1.13) crashes in `fckit_shared_ptr_final_auto -> owners()` (garbage vtable pointer, address
  `0x7fxx`) when gfortran 13 runs the auto-generated finalizer of the BUMP registry node (via `Geom_type` ATLAS
  components) in `bump_dealloc_c`, at `SaberCentralBlock` teardown. The crash is at exit, before OOPS writes
  `.run.ref`, so every test using BUMP NICAS (`parameters_bump*`, `dirac_bumploc`, all EnVar/hybrid/EDA/RTPP) failed.
  Numerics are untouched. Found with gdb (`apt-get install gdb` as root in the container, then `setpriv` to the
  build user; `GFORTRAN_CONVERT_UNIT=big_endian:101-200` must be set as ctest does).
- `mpas-jedi-esmf-init-once.patch`: `mpas_geom_mod.F90` calls `ESMF_Initialize` only if `.not.ESMF_IsInitialized()`
  and does not `ESMF_Finalize` in `geo_delete`. Cause: external ESMF 8.x cannot be re-initialised after
  `ESMF_Finalize`, so the second `Geometry` constructed in one process aborted in `mpas_init` ("Object being used
  after deletion", "need real calendar"): `geometry`, `geometry_iterator_{2d,3d}_2pe`.

## Results (61 PASS, 0 FAIL, 0 PASS-exit-crash after H0b; 39 PASS / 22 FAIL before)
Before H0b, classification of the 22 failures: 19 were the BUMP-registry finalizer crash (an environment/stack
mismatch, container fckit 0.13 versus the pinned 0.11: `parameters_bumpcov`, `parameters_bumploc`,
`parameters_bumploc_regional`, `parameters_bumpcov_2pe`, `parameters_bumploc_2pe`, `dirac_bumploc` (flaky: 2 of 4
runs), `3denvar_bumploc`, `3denvar_multi_resolution`, `3denvar_multi_resolution_regional`, `3denvar_amsua_allsky`,
`3denvar_amsua_bc`, `3dhybrid_bumpcov_bumploc`, `3dhybrid_bumpcov_bumploc_2pe`, `4denvar_VarBC`,
`4denvar_VarBC_nonpar`, `4denvar_bumploc`, `4dhybrid_bumpcov_bumploc`, `eda_3dhybrid`, `rtpp`); 3 were the external-ESMF
re-initialisation abort (`geometry`, `geometry_iterator_2d_2pe`, `geometry_iterator_3d_2pe`). None were missing test
data or a missing CMake option (the test data are the git-lfs repos in PINS.txt, already present). The earlier
saber `-O0` workaround stays (it is what makes `dirac_bumpcov`/`3dvar_bumpcov` stable).
