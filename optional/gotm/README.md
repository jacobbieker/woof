# GOTM turbulence closures (opt-in, GNU GPL)

Read `NOTICE.md` and `LICENSE` first. With this on, the combined program is subject to the GPL if you pass it on to
others.

In a source checkout, set `WOOF_ENABLE_GOTM=1`, and in the E3SM v3.2.0 ocean's options
`config_use_gotm = .true.`, `config_use_cvmix = .false.` and `config_gotm_namelist_file` (a `gotmturb.nml`). Exact
mode gives E3SM's words. In correct mode Redi's vertical term survives GOTM (`woof_e3sm_gotm_redi`) and the
coefficients at the surface are zero (`woof_e3sm_gotm_surface`).

Refused by name: a namelist GOTM stops at, CVMix beside GOTM, and columns of fewer than three levels.
`len_scale_method = 6` (Bougeault and Andre) can give NaN where the stratification changes sign within a column, in
E3SM as here.

```
WOOF_ENABLE_GOTM=1 pixi run -e default python -m pytest optional/gotm/tests
```

To write the fixture again: `GOTM_SOURCE=<GOTMcode> tools/e3sm_ocean_oracle/build.sh ...`, then
`python optional/gotm/oracle/cases.py BUILD_DIR`.
