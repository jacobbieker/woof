# Noah-MP v5.0 opt-in: terms and provenance

Everything under `optional/noahmp_v5/` is an **opt-in** under **UCAR's Noah-MP terms**, not the Apache License
2.0 that covers the rest of WOOF. It is off by default. It is in no wheel (`metal-woof`, `recast-woof`), no sdist,
no container image, no release snapshot (`RELEASE-EXCLUDE.txt`) and no default build. The source repository, and
so the source archives GitHub makes of its tags, do hold this folder.

It loads only in a source checkout, and only for a run that names the terms: `--licence-opt-in ucar-noahmp` (or
`WOOF_HEX_LICENCE_OPT_IN=ucar-noahmp`) on an MPAS suite run that selects `config_lsm_scheme='sf_noahmp'`. No
second switch is needed, and no default selects it.

## Licence, as found

The code here is a port of NCAR's community Noah-MP land surface model, version 5.0, as MPAS-Model v8.4.2 carries
it in `src/core_atmosphere/physics/physics_noahmp` (MPAS-Dev/MPAS-Model commit
`f34984b2c89353cf31c235b08d3b4acd96b37bb3`). `LICENSE` in this directory is that tree's
`physics_noahmp/LICENSE.txt`, unchanged (sha256
`bd58c64131e08711ea7eb436f7a9520187626e6dcd0550fd6947f3060697d212`; the RRFSx MPAS-Model fork carries the same
file). Note its clause 1: **you may not sell, license or transfer for a fee the Software, or any work that in any
manner contains the Software.** A build or a product that contains this directory may therefore not be sold, and
the sale-safe distributions above do not contain it.

Notice required by clause 9 of the terms:

> The source of this material is the Research Applications Laboratory at the National Center for Atmospheric
> Research, a program of the University Corporation for Atmospheric Research (UCAR) pursuant to a Cooperative
> Agreement with the National Science Foundation; ©2007 University Corporation for Atmospheric Research. All
> Rights Reserved.

Scholarly works associated with, related to or derived from it must display:

> The Noah-MP modeling system was developed at the National Center for Atmospheric Research (NCAR) with
> collaborations from university partners. NCAR is sponsored by the United States National Science Foundation.

This is not the version available from UCAR or from LANS and UCAR's MPAS distribution, and neither UCAR, NCAR,
LANS nor their contributors endorse it or support it. Clause 5 of the terms forbids using the names UCAR/NCAR to
endorse or promote a product.

## What is here

| here | what it is | status |
| --- | --- | --- |
| `woof_noahmp_v5/__init__.py` | the package door: names the upstream pin and the ports it carries (`PORTS`) | present |
| `tools/fortran.py`, `tools/translate.py` | the translator: physics_noahmp's Fortran into CUDA C++ word for word | present |
| `woof_noahmp_v5/kernels/noahmp_v5.cuh` | its output: NoahmpDriverMain's step (137 routines), generated | present |
| `woof_noahmp_v5/column.py` | that step on the GPU: CUDA through NVRTC, Metal through woof's translator | present |
| `oracle/` | the gfortran oracle (physics_noahmp at the native library's flags), its harness and cases | present |
| `tests/` | the grades, and fixtures the oracle wrote | present |
| `tools/mpas_glue.py`, `tools/translate_init.py` | MPAS's Noah-MP glue (driver_lsm_noahmp, init_lsm_noahmp) and the host init's generator | present |
| `woof_noahmp_v5/host_init.py`, `kernels/noahmp_v5_init.py`, `data/NoahmpTable.TBL` | NoahmpIOVarInitDefault and NoahmpReadTable on the host, and UCAR's table | present |
| `woof_noahmp_v5/noahmp_v842.py` (`noahmp_v842`) | the hex MPAS v8.4.2 suite route's (R2) resident binding | present |
| `urban_v842` | `config_urban_physics` with Noah-MP: MPAS v8.4.2 sets sf_urban_physics = 1, so urban cells take the table's natural vegetation (ConfigVarInTransfer) and keep their vegetation at init (NoahmpInitMain); MPAS v8.4.2 couples no urban canopy model to Noah-MP | present (in `noahmp_v842`) |
| `woof_noahmp_v5/rrfs_noahmp.py` (`rrfs.noahmp`), `kernels/noahmp_v5_rrfs_1d6e370e.cuh` | the RRFS fork's Noah-MP v5.0 (RRFSx/MPAS-Model 1d6e370e7b43a332074809f170532a216c2212fb: its own translation, which differs from v8.4.2's in Q2MXY and toMPAS's zsnsoxy copy; 44c084944e17f7098668bef6d1e353d12e3c2d1a: v8.4.2's translation, the same routines word for word) on the RRFS fork route's resident path | present (1d6e370e row; the 44c0849 row's resident glue admits no Noah-MP selection yet) |
| `kernels/noahmp_v5_wrf_hydro.cuh` (in `noahmp_v842`) | `--wrf-hydro` with `sf_noahmp` on the R2 resident path: MPAS v8.4.2's physics_noahmp as a -DWRF_HYDRO build compiles it (WaterVarInTransfer's sfcheadrt and zwatble2d, WaterMain's ponded head, WaterVarOutTransfer's infxsrt, soldrain and qtiledrain; the balance-error stops that build drops), coupled through woof.hex.mpasphys.wrf_hydro_v842 | present |

The translator reads woof's tools/chem_f2cu for its exact-arithmetic helpers (IEEE rounding of folded constants,
literals); it changes nothing there, and tests/test_chem_f2cu_outputs_regenerate.py holds every kernel chem_f2cu
generates to its committed bytes.  The fixtures and the generated header are derived from UCAR's code and are under
its terms with the rest of this directory.

With the opt-in, `config_lsm_backend='hex-cuda'` with `sf_noahmp` runs `noahmp_v842` on the R2 resident path; a tree
without this package refuses it by name, and the native-cpu backend runs Noah-MP from the user's own MPAS build
(`woof hex physics-resources build --licence-opt-in ucar-noahmp`), as without this package.

Each ported file names the upstream file it transcribes and keeps UCAR's terms; none of it is Apache-2.0.
