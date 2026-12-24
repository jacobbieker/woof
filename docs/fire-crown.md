# Crown fire (`fire_crown`, opt-in, non-WRF)

WRF has no canopy or crown fire. In WRF 4.8.1 `phys/module_fr_fire_driver.F` sets the canopy heat and
water fluxes `canhfx` and `canqfx` to zero ("we do not have canopy fluxes yet"), and the canopy rows of
the fuel table (`fci_d`, `fct`, so `fcbr = fci_d / fct`, `hfgl`, `fuelmc_c`) are read but never used.
WRF's `fire_crwn_hgt` and `fire_ext_crwn` only shape a canopy flux that is always zero.

`fire_crown` is a woof extension that fills those fluxes. **It is not WRF.** The default, `fire_crown = 0`,
keeps WRF's zero canopy fluxes, and runs are word-for-word what they were before the option existed. Exact
mode (`physics.mode = "exact"`) refuses `fire_crown`.

## Keys (`[fire]` or a fire domain's table)

| key | default | meaning |
| --- | --- | --- |
| `fire_crown` | `0` | `0` off (WRF); `1` Van Wagner (1977) crown initiation; `2` heat-flux threshold `hfgl`. Non-WRF. |
| `fire_crown_cbh` | `0.0` | Canopy base height, m, for `fire_crown = 1` when no `CANOPY_BASE_HEIGHT` plane is admitted. Non-WRF. |

The fuel parameters come from `namelist.fire` (`fire_fuel_namelist`) or WRF's defaults: `fci_d` and `fct`
per fuel category, and `hfgl`, `fuelmc_c` and `cmbcnst` from `&fuel_scalars`. In WRF's default table only
categories 4 (chaparral) and 8-13 (timber and slash) carry canopy fuel.

## The model

This runs on every fire-grid node.

- **Canopy present.** The node's fuel category has `fci_d > 0` and `fct > 0`. If the run admits the canopy
  planes ([fire-inputs.md](fire-inputs.md)), the node also needs `CANOPY_BASE_HEIGHT > 0`.
- **Initiation, `fire_crown = 1`.** This follows Van Wagner (1977). The canopy ignites when the surface
  fire-line intensity `I` exceeds `I0 = (0.010 z (460 + 25.9 m))^1.5` kW m-1. Here `z` is the canopy base
  height in m: the `CANOPY_BASE_HEIGHT` plane, else `fire_crown_cbh`. `m` is the foliar moisture in percent,
  `100 * fuelmc_c`. `I` is Byram's intensity on the front, as WRF's `calc_flame_length` diagnoses it
  (`FLINEINT`).
- **Initiation, `fire_crown = 2`.** The canopy ignites when the surface fire's heat flux `FGRNHFX` exceeds
  `hfgl` (W m-2). This is the rule of the Clark-Coen coupled atmosphere-fire model, which is where the WRF
  fuel table's `hfgl` comes from (Clark et al. 2004; Coen 2005).
- **Consumption.** The canopy burns from the start of the fire step in which it ignites. Its dry fuel
  `fci_d` (kg m-2) burns at the constant rate `fcbr = fci_d / fct` until none is left.
- **Release.** With `dm` the dry canopy mass burnt in a step of length `dt`:
  - `FCANHFX = dm/dt * cmbcnst`: the heat released is the canopy fuel consumed times its heat content.
  - `FCANQFX = dm/dt * (fuelmc_c + 0.56) * xlv`: the canopy fuel's moisture plus the water of combustion,
    0.56 kg per kg of dry fuel. This is the same accounting as WRF's surface `heat_fluxes`.

The coupler sums the fire cells to the atmosphere's `CANHFX` and `CANQFX`, the same way it sums the surface
fluxes (times `fire_atm_feedback`). WRF's own canopy profile in the fire tendency then releases them above
`fire_crwn_hgt` with extinction depth `fire_ext_crwn`, or with the truncated Gaussian under
`fire_sfc_flx = 1`.

Crown fire changes neither the surface spread nor the level set. Canopy burning adds no smoke tracer.

## Output and receipts

- Runs with `fire_crown > 0` write two extra fire-grid history fields:
  - `FIRE_CROWN_TIGN`: canopy ignition time, s; `1e30` means not ignited.
  - `FIRE_CROWN_FUEL`: dry canopy fuel left, kg m-2.
- They also write two global attributes:
  - `FIRE_CROWN_MODEL`: `van_wagner_1977` or `heat_flux_threshold_hfgl`.
  - `FIRE_CROWN_WRF`: the non-WRF label.
- The restart's fire setup identity and the `fire-ideal` receipt (`non_wrf.fire_crown`) record the settings
  under the same label.
- A restart continues the crown fire exactly. A restart taken with a different `fire_crown` setting is refused.

## Limits

- A fire grid split across devices refuses `fire_crown`.
- The hex fire patch (`woof.hex.fire_patch`, `woof hex forecast --fire-patch`) carries it with
  `fire_crown_cbh` only (it has no `CANOPY_BASE_HEIGHT` plane); see docs/public/FORK.md.

## References

- Van Wagner, C. E. (1977). Conditions for the start and spread of crown fire. *Canadian Journal of Forest
  Research* 7(1), 23-34. doi:10.1139/x77-004.
- Clark, T. L., Coen, J. and Latham, D. (2004). Description of a coupled atmosphere-fire model.
  *International Journal of Wildland Fire* 13(1), 49-63. doi:10.1071/WF03043.
- Coen, J. L. (2005). Simulation of the Big Elk Fire using coupled atmosphere-fire modeling. *International
  Journal of Wildland Fire* 14(1), 49-59. doi:10.1071/WF04047.
- Mandel, J., Beezley, J. D. and Kochanski, A. K. (2011). Coupled atmosphere-wildland fire modeling with WRF
  3.3 and SFIRE 2011. *Geoscientific Model Development* 4, 591-610. doi:10.5194/gmd-4-591-2011.
