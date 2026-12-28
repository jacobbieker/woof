# E3SM MALI ice-shelf melt oracle

Written by `tools/mali_oracle/build_e3sm.sh` (`run_e3sm_melt_r4`, `_r8`) and `make_e3sm_fixture.py`, 2026-12-28, in
an Ubuntu 24.04 container on x86_64 (GNU Fortran 13.3.0, glibc 2.39).

- Source: E3SM `f5749c3cb458d5501309bf31148ff08ce2136696`, `components/mpas-albany-landice` and
  `components/mpas-framework`, byte-unmodified (`tools/mali_oracle/SOURCES-E3SM.sha256`; BSD 3-Clause).
- Flags: `-O0 -ffp-contract=off`, with `-DSINGLE_PRECISION` at RKIND 4 and MPAS's `-fdefault-real-8
  -fdefault-double-8` at RKIND 8; `mpas_geometry_utils.F` adds `-ffrontend-optimize` (MATMUL inlined). E3SM builds RKIND 8 only; its shared
  constants (`share/util`) are compiled in binary32 for RKIND 4.
- Driver: `run_e3sm_melt.F90` calls `li_calculate_mask`, writes its `cellMask` (the port starts from it), then calls
  `li_basal_melt_floating_ice`.

| case | mesh (20 x 20 cells) | option |
|---|---|---|
| `profile` | uniform | 'temperature_profile', Registry defaults |
| `profile_shallow_sill` | variable resolution | a sill above the thermocline's foot, sea level 12.5 m |
| `profile_variability` | variable resolution | a thermocline that varies in time (`sin`) |
| `ismip6`, `ismip6_varres` | uniform, variable resolution | 'ismip6', five basins |
| `ismip7_constant` | uniform | 'ismip7', constant salinity |
| `ismip7_data` | variable resolution | 'ismip7', 3-D salinity |
| `ismip6_shallow_layers` | variable resolution | 'ismip6', ocean layers that end above the deeper drafts |
| `ismip7_near_bed` | variable resolution | 'ismip7', 3-D salinity, a bed within 30 m of the shelf |

Each has a grounded dome, a shelf, thin floating ice at its front, open ocean and a floating lake inside the dome.

Fields, `<case>/<field>`: `errors` (all 0), `cellMask` (before the call), `connectedOceanMask`,
`floatingBasalMassBal`, `TFdraft`, `Sdraft`. `inputs.sha256` is the digest of each case's input stream
(`woof.verify.mali_melt_oracle.input_bytes`).

At RKIND 8 `profile_variability` runs only with `WOOF_GLIBC239_LIBM64=1` (glibc's binary64 `sin`). Graded by
`tests/test_mali_e3sm_parity.py` and `woof hex ice verify`; every word must be bit-identical.
