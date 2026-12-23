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

Two more faults are corrected by `woof_e3sm_gotm_length_search = 'energy'`, which correct mode sets too (it includes
what `'layer'` does; `'gotm'` keeps GOTM's searches):

- An `lu` that is short by that layer but positive stays short in GOTM. Here it gets the layer's thickness too.
- GOTM's downward search has the wrong sign and starts a layer too low. In stable water it runs almost to the bottom:
  `ld` is the thickness of all layers under the one below the interface, and zero at the lowest interface, where the
  length is then zero and the dissipation infinite. Here it is the upward search turned over, from the layer below the
  interface to the one where the energy is used up, or to the bottom.

One rule of GOTM's stays, in both directions: a parcel that reaches the last layer, at the surface or the bottom, takes
it whole, even if its energy ends inside it.

Lengths before and after, in the columns of `oracle/cases.py` (174 interfaces; synthetic water, one step):

| columns | `length_lim` | not zero before | of these unchanged | after / before: 5 %, median, 95 % |
| --- | --- | --- | --- | --- |
| stable | on | 134 | 134 | 1, 1, 1 |
| stable | off | 134 | 0 | 0.02, 0.07, 0.25 |
| random | on | 134 | 70 | 0.84, 1, 2.5 |
| random | off | 134 | 48 | 0.05, 1, 2.5 |

The other 40 were zero, with an infinite dissipation, and are positive now.

A column before and after: Kato and Phillips' experiment (constant wind, `u* = 0.01`, `N2 = 1e-4`, no rotation) in 200 m
of water, 1 m layers, 60 s steps, with first-order stability functions (`turb_method = 2`, `stab_method = 3`), after 30 h:

| closure | `length_lim` | length 5, 10, 20 m down | strongest stratification at |
| --- | --- | --- | --- |
| method 6, `'gotm'` | off | 31.1, 33.1, 9.7 m | 62 m |
| method 6, `'energy'` | off | 7.4, 8.8, 3.2 m | 56 m |
| method 6, `'gotm'` | on | 9.6, 4.6, 1.8 m | 49 m |
| method 6, `'energy'` | on | 7.2, 4.9, 1.8 m | 49 m |
| k-epsilon | on | 1.5, 2.0, 1.0 m | 34 m |

The experiment's fit, `1.05 u* sqrt(t/N)`, gives 34.5 m. Method 6 mixes too deep with these settings, repaired or not.

Refused by name: a namelist GOTM stops at, CVMix beside GOTM, and columns of fewer than three levels.

```
WOOF_ENABLE_GOTM=1 pixi run -e default python -m pytest optional/gotm/tests
```

To write the fixture again: `GOTM_SOURCE=<GOTMcode> tools/e3sm_ocean_oracle/build.sh ...`, then
`python optional/gotm/oracle/cases.py BUILD_DIR`.
