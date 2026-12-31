# IFS gravity-wave drag oracle

The reference for WOOF's port of the IFS CY48R1.1 gravity-wave drag schemes:

- `GWDRAG`: Lott and Miller subgrid-orography drag (wave stress, low-level blocking, wake). It
  returns the coefficients the IFS vertical diffusion applies (`du/dt = soteu - sobeta u`).
- `GWDRAG_WMS`: Warner-McIntyre-Scinocca non-orographic gravity-wave drag (tendencies and fluxes).

`run_ifs_gwd.F90` links OpenIFS's own objects (`libarpifs.DP`) from the SCM oracle build
(`tools/openifs_scm_oracle/build.sh`; Apache-2.0, `licenses/LICENSE-OpenIFS-Apache-2.0.txt`). It
sets up the constants and both schemes with OpenIFS's own `SETUP_CONSTANTS`, `SUGWD` and `SUGWWMS`,
all at their defaults (empty `NAMSCEN`/`NAMGWD`/`NAMGWWMS`). Then it calls both schemes on every
input column, as `CALLPAR` does. No OpenIFS source is copied here.

```
tools/ifs_gwd_oracle/build.sh <scm-work>       # the work dir of tools/openifs_scm_oracle
<scm-work>/env/.pixi/envs/default/bin/python -I tools/ifs_gwd_oracle/generate.py <scm-work>
```

## Fixture inputs

`tests/data/ifs_gwd_oracle/{L137,L69}.npz`, about 300 KB, with `manifest.json` giving units and
the sha256 of each file:

- Base columns: the six SCM states of `tests/data/openifs_scm_oracle`, on IFS L137 and on an L69
  grid made from every other L137 half level.
- Eight wind variants per state: scaled, rotated, and with a uniform jet.
- Drawn per column: the subgrid-orography standard deviation (0 to 1 km), anisotropy,
  orientation and slope, the latitude, and the grid length (1.5 to 80 km). Below 3.5 km the
  non-orographic launch flux is zero.

The setup integers (`nktopg`, `ngwdlim`, `ngwdtop`, `nlaunch`) and `gtphygwwms` are outputs too. They
come from the grid's reference pressures `stpre`, which are the half-level means of `A + B p0`.

## Compiler

The driver uses the library's own Bit flags (`-O2`, x86-64 baseline, `-finit-real=snan`, FP traps),
except `-fconvert`. Its stream I/O is native-endian.
