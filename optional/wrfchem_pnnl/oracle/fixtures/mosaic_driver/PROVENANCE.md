# mosaic driver oracle provenance

WRF v4.8.1. The files in `oracle/mosaic_driver/SOURCES.sha256` compile whole and unchanged, but for
`chem/module_mosaic_driver.F`, whose `mosaic_aerchem_driver`, `mapaer_tofrom_host`, `init_data_mosaic_asect`,
`init_data_mosaic_ptr` and `aerchem_debug_dump` are copied byte for byte into a module of that name at build time.
`module_state_description` numbers CBMZ_MOSAIC_4BIN's chem species (chem_opt 7) and ECBMZ_MOSAIC's emis_ant species
(emiss_opt 4) from the Registry, with the Registry's package values (`gen_state.py`). Everything is sha256-checked.
What is committed here is the oracle's numeric output and no code.

Reference compiler: GNU Fortran (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Reference libc: Ubuntu GLIBC
2.39-0ubuntu8.9 (docker image `noah-oracle:u2404`). Flags: those of `oracle/mosaic` (`-O0 -finit-local-zero`).

Three modes, 28 cases of one 20-level column each, every case in a fresh process right after
`init_data_mosaic_asect` (as each kernel column starts from the set-up's module state), one file per array with the
case the last dimension: `a/` (`mosaic_aerchem_driver`: chem, moist, T, p, rho in, chem out), `d/`
(`mosaic_drydep_driver`: ust and the aerodynamic resistance in, ddvel and chem out), `e/` (`mosaic_addemiss`:
emis_ant, the 10 m wind, land mask and per-level fields in, chem and the sea-salt flux out; sea salt off and by its
schemes 1, 3 and 4). `runtime` is the kernel's set-up input (oracle/mosaic_driver/runtime_names.txt order).
