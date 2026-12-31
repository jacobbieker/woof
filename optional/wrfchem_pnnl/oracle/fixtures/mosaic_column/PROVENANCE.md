# mosaic column oracle provenance

WRF v4.8.1. The MOSAIC modules in `oracle/mosaic_column/SOURCES.sha256` compile whole and unchanged;
`init_data_mosaic_asect` and `init_data_mosaic_ptr` are copied byte for byte from `chem/module_mosaic_driver.F`
into one wrapper module at build time; `module_state_description` numbers CBMZ_MOSAIC_4BIN's species (chem_opt 7)
from `Registry/registry.chem` (`gen_state.py`). Everything is sha256-checked. What is committed here is the oracle's
numeric output (float32 and int32 arrays) and no code.

Reference compiler: GNU Fortran (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Reference libc: Ubuntu GLIBC
2.39-0ubuntu8.9 (docker image `noah-oracle:u2404`). Flags: those of `oracle/mosaic` (`-O0 -finit-local-zero`).

`columns/` holds 42 columns of 20 levels, each run in a fresh process (WRF's first column of a step), one file per
array with the column the last dimension: the setup fields, `rsub_in` (ltot2 = 100 species, 20 levels), `clm`
(cairclm, ptotclm, relhumclm per level), `dtchem`, `n2o5` (the namelist's n2o5_hetchem), then `rsub_out` and
`istat` (newnuc's, coag's). New particles form in 6 columns (the near-clean and aerosol-free ones, aloft);
coagulation acts in 15.
