# WRF v4.8.1 chem_prep oracle

WRF commit e209f84a1a811424990a8f2f373a0b77c0d35f0d (tag v4.8.1), public domain.
GNU Fortran (Ubuntu 15.2.0-16ubuntu1) 15.2.0, glibc 2.43-2ubuntu2.7
(ubuntu:26.04 container). Flags and source pins: tools/chem_wrf481_oracle
(build.sh, SOURCES.sha256); BUILD.txt records the generated wrapper's hash.

Build: bash tools/chem_wrf481_oracle/build.sh WRF481_SOURCE_ROOT build

The columns are tools/chem_wrf471_oracle/run_chem_prep.F90's (families 1-4,
nz 49 and 59), each run at use_theta_m 0 (_thm0) and 1 (_thm1), with
P_QV = PARAM_FIRST_SCALAR = 2 so WRF 4.8.1's dry-theta branch
(module_chem_utilities.F:80-86) is taken under use_theta_m = 1. The _thm0
inputs and every output except rho are byte-identical to the 4.7.1 fixtures
(tests/data/oracles/chem/core/chem_prep); rho is 1/alt (WRF 4.8.0 change C1).
Published: every _thm1 case and two _thm0 cases (family1_nz49,
family4_nz59), within the repository's per-PR file budget; the other _thm0
outputs differ from the 4.7.1 fixtures in rho alone, which is 1/alt.
fixtures.sha256 pins every binary and MANIFEST.txt in this directory.
