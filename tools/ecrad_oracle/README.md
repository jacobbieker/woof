# ecRad oracle

The reference for WOOF's port of ecRad, ECMWF's radiation scheme (the IFS's since CY43R3), offered as an
opt-in radiation option. ecRad 1.8.0 is the pin (github.com/ecmwf-ifs/ecrad, tag 1.8.0, commit 16cdc967,
the latest tagged release). OpenIFS CY48R1.1 carries its own untagged ecRad snapshot in
`ifs-source/radiation`; no ecRad tag matches it (the nearest, 1.2.0, differs in 821 lines and has no
ecCKD), so the tagged release is the clearer reference.

`build.sh` builds ecRad's own standalone driver (`bin/ecrad`) with its Makefile, unmodified apart from
`-O2` and OpenMP off, using the OpenIFS SCM oracle's toolchain (`tools/openifs_scm_oracle`). `generate.py`
writes the input columns, runs the configurations and records the words. No ecRad source or data file
is copied here.

```
systemd-run --user --scope -p MemoryMax=16G tools/ecrad_oracle/build.sh <scm-work> <work-dir>
<scm-work>/env/.pixi/envs/default/bin/python -I tools/ecrad_oracle/generate.py <scm-work> <work-dir>
```

## Fixtures

`tests/data/ecrad_oracle`, about 5.8 MB, with `manifest.json` giving the columns, the namelists, units
and the sha256 of each file:

- `inputs.npz`: 30 columns on IFS L137. They are the six OpenIFS SCM states (BOMEX and TWPICE,
  records 0, 1 and 48) in five cloud variants: the SCM's own clouds, clear, liquid, ice and mixed.
  The inputs the SCM states do not carry are formed in `generate.py`: half-level temperature, ozone,
  well-mixed gases, effective radii, overlap, fractional standard deviation, surface, sun and McICA
  seeds. Six of the columns are at night.
- `mcica.npz`, `tripleclouds.npz`, `spartacus.npz`, `ecckd_tripleclouds.npz`: the broadband fluxes
  (all-sky and clear-sky, direct shortwave), cloud cover and the longwave surface derivatives. The
  first three use RRTMG-IFS gas optics with SOCRATES liquid and Fu-IFS ice optics, exponential-random
  overlap and no aerosols. The last uses ecCKD gas optics with general cloud optics. SPARTACUS and
  ecCKD are recorded for later lanes; the port starts with McICA and Tripleclouds.
- `optics.npz`: the gas and cloud optics ecRad hands its solvers (`radiative_properties.nc`). These
  are the same words for McICA and Tripleclouds, which `generate.py` checks. They are kept in full for
  ten columns (BOMEX record 0 and TWPICE record 48, all variants), with a sha256 per column for all 30.

## Licences

ecRad is Apache-2.0, (C) ECMWF (`licenses/LICENSE-ecRad-Apache-2.0.txt`,
`licenses/NOTICE-ECMWF-ecRad.txt`). Its gas optics (`ifsrrtm`, `data/RADRRTM`, `data/RADSRTM`) are
AER's RRTMG, 3-clause BSD (`licenses/LICENSE-AER-RRTMG-BSD-3-Clause-ecRad.txt`). The ecCKD definition
files in `data/` carry no terms of their own and ship under the repository's Apache-2.0 licence.

## RRTMG-IFS tables

`dump_rrtm_tables.F90` links the ecRad build's libraries, runs ecRad's own table setup (`SURRTAB`,
`SURRTPK`, `SURRTRF`, `RRTM_INIT_140GP`, `SRTM_INIT`, as `setup_gas_optics` does) and writes every table
the gas optics read at run time. `woof/core/ecrad_tables.json` pins the sha256 of each one. WOOF builds the
same tables from ecRad's fetched sources (`woof/core/ecrad_tables.py`), and the build must match every
pin.

```
E=<scm-work>/env/.pixi/envs/default; S=<work-dir>/ecrad
$E/bin/gfortran -O2 -cpp -ffree-line-length-none -I$S/include -I$S/mod tools/ecrad_oracle/dump_rrtm_tables.F90 \
  -L$S/lib -lifsrrtm -lutilities -lifsaux -ldrhook -o dump_rrtm_tables
LD_LIBRARY_PATH=$E/lib ./dump_rrtm_tables $S/data tables.bin
```
