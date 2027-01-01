# WRF-Chem PNNL opt-in: terms and provenance

Everything under `optional/wrfchem_pnnl/` is an **opt-in**. It is off by
default. It is in no wheel (`metal-woof`, `recast-woof`) and no default
build, and the release snapshot excludes it (`RELEASE-EXCLUDE.txt`). It loads
only through `woof.optin.load("wrfchem_pnnl")`, with
`WOOF_ENABLE_WRFCHEM_PNNL=1` set in a source checkout. The project owner chose
this arrangement for WRF-Chem's Battelle/PNNL files
(`docs/chem-coupled-aerosol-roadmap.md`, "Licence findings").

## Terms

The code here is a CUDA transcription of WRF v4.7.1 files that carry the
Battelle Memorial Institute notice (DOE contract DE-AC05-76RL01830). Those
files point to the MOSAIC terms of use in `chem/module_mosaic_driver.F`.
`LICENSE` in this directory holds that text, copied verbatim. In short:

1. Users are requested to consult the primary author (Rahul A. Zaveri, PNNL)
   before modifying the code or incorporating it in another code.
2. The code is intended for research and educational purposes. Users are
   requested to contact the primary author about any commercial application.
3. Publications that use it are requested to cite the references `LICENSE`
   lists.

These are requests, not a licence grant. That is why the code is never in a
wheel and never in the default build. **Commercial users must ask PNNL
before enabling this opt-in.** The government and the contractor give no
warranty and accept no liability. No endorsement by PNNL, Battelle or the
DOE is implied.

The default build gets the same capabilities from clean-room implementations
written from the published papers: activation from Abdul-Razzak and Ghan
(2000), and optics from volume-mixing and Maxwell-Garnett averaging with
Bohren and Huffman (1983) Mie. It takes nothing from these files. They are
graded against this opt-in within a stated tolerance.

## Numerical Recipes

`phys/module_mixactivate.F` computes its error function with
`erfc_num_recipes`, which is headed "from press et al, numerical recipes,
1990". Numerical Recipes' licence does not permit redistribution, so that
function is **not** here, opt-in or not. The exact path builds it on your
machine from your own WRF tree (`WOOF_WRF_SOURCE=/path/to/WRF`, the rule
`woof/core/chem_byo.py` follows), and without that tree the activation
kernel refuses by name.

## Source

| WOOF file | WRF v4.7.1 source |
| --- | --- |
| `woof_wrfchem_pnnl/activate.cu`, `activate.py`, `tools/transcribe_activate.py` | `phys/module_mixactivate.F`: `activate`, `maxsat`, `maxsat_init`, `erf_alt`, the column driver `mixactivate` with `explmix` and `loadaer`, and `cal_cldfra2` from `phys/module_radiation_driver.F` (public WRF code), translated by `tools/chem_f2cu` with the control-flow restatements the transcriber lists; `erfc_num_recipes` is translated only into a local cache from your own tree |
| `oracle/activate/` (harness, extraction list, build script; the WRF files are read from your tree, not copied), `oracle/fixtures/activate/` and `oracle/fixtures/mixactivate/` (numeric output only) | the same routines, compiled unchanged |

| WOOF file | WRF v4.8.1 source |
| --- | --- |
| `woof_wrfchem_pnnl/mosaic.cu`, `mosaic.py`, `tools/transcribe_mosaic.py` | `chem/module_mosaic_therm.F`: MOSAIC v1's box `mosaic` and its call tree (114 routines: MESA, ASTEM, the SOA partitioning, `load_mosaic_parameters`), with the module variables of `chem/module_data_mosaic_therm.F`, `module_data_mosaic_asect.F` and `module_data_mosaic_other.F`, translated by `tools/chem_f2cu` with the restatements the transcriber lists. These files and `chem/module_mosaic_driver.F` (which holds the terms) are byte-identical in v4.7.1 and v4.8.1, and carry the same Battelle notice and MOSAIC terms of use as `LICENSE` |
| `oracle/mosaic/` (harness, generated setup lists, build script; the WRF files are read from your tree, not copied), `oracle/fixtures/mosaic/` (numeric output only) | the same files, compiled whole and unchanged |
| `woof_wrfchem_pnnl/mosaic_column.cu`, `mosaic.py` (`launch_column`), `tools/transcribe_mosaic_column.py` | the column step: `aerchemistry` (`chem/module_mosaic_therm.F`), `move_sections` and its helpers (`chem/module_mosaic_movesect.F`), `mosaic_newnuc_1clm` with the Wexler and ternary nucleation boxes (`chem/module_mosaic_newnuc.F`), `mosaic_coag_1clm` and `coagsolv` (`chem/module_mosaic_coag.F`), with the box above |
| `oracle/mosaic_column/` (harness, stubs, Registry-to-module generator, build script; `init_data_mosaic_asect` and `init_data_mosaic_ptr` are extracted from your `chem/module_mosaic_driver.F` at build time, not copied), `oracle/fixtures/mosaic_column/` (numeric output only) | the same files, compiled unchanged |
| `woof_wrfchem_pnnl/mosaic_driver.cu`, `mosaic.py` (`Setup`), `tools/transcribe_mosaic_driver.py` | the driver layer: `init_data_mosaic_asect`, `init_data_mosaic_ptr`, `mapaer_tofrom_host` and `mosaic_aerchem_driver` (`chem/module_mosaic_driver.F`), `esat_gchm` and `init_csuesat` (`chem/module_mosaic_csuesat.F`), `mosaic_drydep_driver` with `mosaic_drydep_1clm` and `aerosol_depvel_2` (`chem/module_mosaic_drydep.F`), `mosaic_addemiss` with its sea-salt routines (`chem/module_mosaic_addemiss.F`), with the column step above |
| `oracle/mosaic_driver/` (harness, stubs, Registry-to-module generator, build script; the driver routines are extracted from your tree at build time, not copied), `oracle/fixtures/mosaic_driver/` (numeric output only) | the same files, compiled unchanged |
| `woof_wrfchem_pnnl/mosaic_mixactivate.py` | `mosaic_mixactivate` (`chem/module_mixactivate_wrappers.F`): MOSAIC's aerosol description and the bulk hygroscopicity it hands `mixactivate`, restated in Python from the set-up's module data |
| `oracle/mosaic_mixactivate/` (harness, a stand-in `mixactivate` that writes its arguments, build script; `mosaic_mixactivate` is extracted from your `chem/module_mixactivate_wrappers.F` at build time, not copied), `oracle/fixtures/mosaic_mixactivate/` (numeric output only) | the same files, compiled unchanged |
| `woof_wrfchem_pnnl/mosaic_cloudchem.cu`, `mosaic.py` (`Setup.cloudchem`), `tools/transcribe_mosaic_cloudchem.py` | MOSAIC's cloud chemistry: `mosaic_cloudchem_driver` and its call tree (`chem/module_mosaic_cloudchem.F`), the CMU bulk aqueous chemistry `aqoperator1` and its call tree with the module data (`chem/module_cmu_bulkaqchem.F`, `chem/module_data_cmu_bulkaqchem.F`) the DVODE integrator it calls (`chem/module_cmu_dvode_solver.F`, netlib's VODE as PNNL converted it), and MOSAIC's wet scavenging (`wetscav_cbmz_mosaic`, `wetscav`, `aerimpactscav`, `gasrainscav`, `initwet` with `calc_1_impact_rate`, `mlinft` and `linsolv`, `chem/module_mosaic_wetscav.F`), on top of the driver layer, translated by `tools/chem_f2cu` with the restatements the transcriber lists (DVODE's GO TOs kept as C gotos, which woof's Metal translator makes structured) |
| `oracle/mosaic_cloudchem/` (harness, build script; the five files compile unchanged from your tree), `oracle/fixtures/mosaic_cloudchem/` (numeric output only) | the same files, compiled unchanged |
| `woof_wrfchem_pnnl/cbmz.cu`, `cbmz.py`, `tools/transcribe_cbmz.py` | CBM-Z: `cbmz_driver` and its call tree (`chem/module_cbmz.F`), the per-regime set-ups (`chem/module_cbmz_rodas_prep.F`), the RODAS3 solver (`chem/module_cbmz_rodas3_solver.F`, one copy per regime), `cbmz_addemiss_anthro` (`chem/module_cbmz_addemiss.F`), `cbmz_init_wrf_mixrats` (`chem/module_cbmz_initmixrats.F`). These files carry the same Battelle notice; their terms of use are `module_cbmz.F`'s, the MOSAIC text above naming CBM-Z (research and educational purposes; commercial use by request to the author) |
| `oracle/cbmz/` (harness, stubs, Registry-to-module generator, build script; nothing of WRF copied), `oracle/fixtures/cbmz/` (numeric output only) | the same files, compiled unchanged |

## BEIS 3.1.4 (not PNNL)

`woof_wrfchem_pnnl/beis.cu` and `beis.py` transcribe WRF v4.8.1's `chem/module_bioemi_beis314.F` (NOAA, with
SMOKE's BEIS3 routines). Its `getpar` carries "COPYRIGHT (C) 2001, MCNC--North Carolina Supercomputing Center, All
Rights Reserved. See file COPYRIGHT for conditions of use." WRF does not carry that COPYRIGHT file. SMOKE's current
repository (github.com/CEMPD/SMOKE) is MIT-licensed by the U.S. Federal Government, but whether that covers the 2001
MCNC text is not stated, so this port is kept with the other restricted WRF-Chem files, behind the same opt-in.
