CMAQ oracles: the unmodified Fortran of US EPA CMAQ, branch MPAS_CMAQ, commit b5d2dcce2343 (MIT licence,
licenses/LICENSE-CMAQ-MIT.txt), built with gfortran 13.3.0 -O0 over glibc 2.39 by tools/cmaq_oracle/*/build.sh, which
first checks the sources against tools/chem_cmaq/SOURCES.*.sha256.

- `ebi_cracmm2`: `make_input.py input.f4`-style points (tools/cmaq_oracle/ebi), one 450 s step; `gas.f4` the
  concentrations after it, `routines.f8` rate constants, rates, HRG results, production and loss of the first 8 points.
- `phot_cracmm2`: `make_input.py june.in.f4 24 20 1` and `december.in.f4 12 20 2` (tools/cmaq_oracle/phot), run with
  `run_phot IN OUT 2016183 140000 450 24 20` and `run_phot IN OUT 2021350 30000 900 12 20`; `ozone.dat` is the seven
  dates of OMI_1979_to_2019.dat they need.
