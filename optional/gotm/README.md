# GOTM turbulence closures (opt-in, GNU GPL)

Read `NOTICE.md` and `LICENSE` first. With this on, the combined program is subject to the GPL if you pass it on to
others.

In a source checkout, set `WOOF_ENABLE_GOTM=1`, and in the E3SM v3.2.0 ocean's options
`config_use_gotm = .true.`, `config_use_cvmix = .false.` and `config_gotm_namelist_file` (a `gotmturb.nml`). Exact
mode gives E3SM's words. In correct mode Redi's vertical term survives GOTM (`woof_e3sm_gotm_redi`) and the
coefficients at the surface are zero (`woof_e3sm_gotm_surface`).

`len_scale_method = 6` (Bougeault and Andre, after Gaspar 1990) in `potentialml.F90` finds how far a parcel can rise,
`lu`, by adding up layers until its energy is used up in one. It then takes the overshoot off `lu` before that layer's
thickness is in it. Where the layer is thicker than those the parcel crossed first, `lu` can be negative and the
length `sqrt(lu*ld)` not a number, in E3SM and in GOTM's master of December 2026. In correct mode
(`woof_e3sm_gotm_length = 'layer'`) such an `lu`, and no other, gets the layer's thickness: the distance at which the
energy is used up.

Two more faults are left as GOTM has them, in both modes:

- An `lu` that is short by that layer but positive stays short.
- The downward search has the wrong sign and starts a layer too low. In stable water it runs almost to the bottom:
  `ld` is the thickness of all layers under the one below the interface, and zero at the lowest interface, where the
  length is then zero and the dissipation infinite.

The first makes the length too short, the second, in stable water, mostly too long, more so the higher above the
bottom. `length_lim = .true.` can hide this: in the stable columns of `oracle/cases.py` the limit sets the length at
all 134 interfaces where it is not zero, with or without a repair. With the limit off, a repaired length there is 2 to
25 % of GOTM's (5th to 95th percentile, median 7 %). That is a rough estimate, on synthetic columns only. The limit
does not act where the stratification is zero: 10 m down in a mixed layer 20 m deep, over `N2 = 1e-4` in 100 m of water
with a turbulent energy of `1e-3`, GOTM's own routine gives 29.8 m and a repaired one 12.2 m.

Refused by name: a namelist GOTM stops at, CVMix beside GOTM, and columns of fewer than three levels.

```
WOOF_ENABLE_GOTM=1 pixi run -e default python -m pytest optional/gotm/tests
```

To write the fixture again: `GOTM_SOURCE=<GOTMcode> tools/e3sm_ocean_oracle/build.sh ...`, then
`python optional/gotm/oracle/cases.py BUILD_DIR`.
