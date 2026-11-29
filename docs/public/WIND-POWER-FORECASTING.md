# Wind-power forecasting: the standard configuration

This page sets out the standard woof configuration for forecasting the
power of an operational wind farm. It gives the whole-farm power, the power
of each turbine, and the wakes that turbines cast on each other. Accuracy
comes first and cost second. Every choice below is either measured here
on a synthetic farm or cited to the literature. [Wind farms](../wind-farms.md)
documents the schemes themselves.

```sh
woof windfarm standard turbines.csv --source hrrr --cycle latest --hours 48 \
    --out farm/forecast.toml
woof go farm/forecast.toml --cycle latest
```

The input is the turbine CSV that the power diagnostic reads (`name, lat,
lon, hub_height_m, rotor_diameter_m, turbine_type`, with an optional
`rated_kw`; see [Output variables](OUTPUT-VARIABLES.md)). One file drives
both the turbine drag and the power output. `woof windfarm standard` does
four things:

1. It centres `woof domain` on the farm, using the variant's nest ladder
   and its rotor-resolving vertical column.
2. It writes the WRF turbine lists (`windturbines-mav.txt`,
   `windturbines.txt`) and one `wind-turbine-N.tbl` for each turbine type,
   derived from the turbine library curve, into `farm/` beside the config.
3. It lays the wind-farm overlay on the config it emitted.
4. It leaves every other key as `woof domain` wrote it.

A run that does not use the generated config is unchanged.
[`configs/windfarm/`](../../configs/windfarm/) holds the three variants
for a synthetic 5 x 8 farm, with no real site.

Options:

- `--variant standard|cheap|heavy` (default `standard`).
- `--scheme mav|fitch_wrf|off` (default `mav`).
- `--tke-factor` (default 0.25).
- `--card` / `--vram-gib`, passed to `woof domain`'s sizing.

## The configuration

| Knob | Standard | Why |
| --- | --- | --- |
| Nest ladder | 12 / 3 / 1 km (`--ladder 12-3-1`), a root of about 1000 km, farm on the 1 km nest | The two wake schemes need several grid cells across the farm before they resolve its wake (Fitch et al. 2012; Tomaszewski & Lundquist 2020; Lee & Lundquist 2017). They need cells no smaller than about 500 m, because a grid parameterization assumes the rotor is sub-grid. At 1 km a 7D x 5D farm of 137 m rotors covers about 7 x 4 cells. The 12 km root brings in the synoptic flow; the 3 km nest resolves convection, so no domain carries a cumulus scheme. |
| Vertical | 70 levels, `p_top` 5500 Pa, `dzbot` 12 m, `dzstretch_s` 1.15, `dzstretch_u` 1.1, `max_dz` 1000 m | This gives 10 layers below 250 m (full levels at about 12, 26, 41, 59, 80, 104, 131, 162, 198 and 239 m), so a 110 m hub with a 137 m rotor spans about 6 layers. Lee & Lundquist (2017) and Tomaszewski & Lundquist (2020) find that wake strength and the TKE plume depend on resolving the rotor with layers of about 10-20 m. Coarser columns weaken the wake. |
| PBL | MYNN 2.5 (`bl_pbl_physics = 5`), every step (`bldt = 0`) | Both schemes couple their TKE source only to MYNN; woof refuses any other PBL. |
| TKE | `bl_mynn_tkeadvect = true`, `windfarm_tke_factor = 0.25` | These are the two corrections of Archer et al. (2020). Without advection, turbine TKE stays in the column that made it; the 0.25 factor removes the double counting of the added TKE. Siedersleben et al. (2020) measured with aircraft that the uncorrected scheme overstates the TKE. |
| Surface layer | MYNN (`sf_sfclay_physics = 5`) | This is the surface layer that pairs with MYNN, and the one WRF wind-energy studies use. |
| Land surface | Noah-MP (`sf_surface_physics = 4`) | Overnight stability sets how far a wake carries, so the soil heat flux and the diurnal cycle of the land matter. |
| Microphysics | Thompson (`mp_physics = 8`) | This is the HRRR-family choice at convection-permitting scales. |
| Radiation | RTE-RRTMGP LW/SW (`ra_*_physics = 4`), every 10 min | Its diurnal heating is good enough for a 48 h stable/convective cycle. |
| Cumulus | none on any domain | 12 km sits in the grey zone, and the farm sits on 1 km. `woof domain`'s profile sets `cu_physics = 0` everywhere. |
| Wake scheme | MAV (`wind_farm_scheme = "mav"`, WRF `windfarm_opt = 2`), XA wake (`windfarm_wake_model = 2`), overlap 4, innermost nest only | MAV adds wakes between turbines inside a cell. At 1 km a cell holds 1-2 turbines, so this matters, and Fitch does not model it. See the measured MAV against `fitch_wrf` below. It costs 2.044x Fitch for the hook but only 1.015x for the whole step ([Wind farms](../wind-farms.md#wrf-input)). The parent nests carry no farm, so they are unchanged when feedback is on. |
| Time step | `woof domain`'s 60 s root (5 x dx), 15 s on d02, 5 s on d03 | This is the CFL-safe WRF default. The scheme acts every step. |
| History | 15 min on the farm nest (the market period), 1 h on the parents | The interval means of the power diagnostic cover each period exactly. |
| Output | `[output] preset = "windfarm"`, `hub_wind = true`, `windfarm_turbines = "farm/turbines.csv"` | This writes hub-height planes and no 3-D volumes. The hub-wind planes are at 40, 80, 100, 120, 150 and 200 m. The per-turbine sidecar `windfarm_d0N_*.nc` gives the REWS, power and CT of each turbine and the farm power (`POWER_FARM_MEAN`), from the library curve at the model's rotor-equivalent wind. That wind already carries the resolved wakes of the cells upwind, so this is the forecast farm power. The wrfout keeps the scheme's per-cell `POWER`. The preset drops MAV's own `TURBINE_POWER` / `FARM_POWER`, which add the wakes inside a cell; leave the preset off to keep them. |
| Restart | `restart_interval_s = 0` | An operational cycle starts from a fresh analysis, not a checkpoint. |

### Icechunk

Add `formats = ["netcdf", "icechunk"]` to `[output]`, or pass
`woof go ... --output-format icechunk`, to commit each frame to an Icechunk
store as it is written ([Icechunk output](ICECHUNK.md)). Request the
variables by their output-request keys (`hub_wind`, `windfarm_turbines`),
not by store variable names.

### Initial and boundary data

- **CONUS: HRRR** (`--source hrrr`). It gives hourly 3 km boundaries and
  assimilates radar and surface data hourly, which is the best start for
  the 0-18 h power ramp.
- **Elsewhere, or beyond 18 h:** `ecmwf-open-data` (IFS, 0.25 deg) or `gfs`.
  IFS generally has the better wind skill; GFS has the longer and more
  frequent archive.
- **Hindcast and verification:** `era5` (ARCO). This is what the
  measurements below use. Its 6-hourly boundaries are the weakest of these
  sources for timing.

Assimilate hub-height data where you have it. Grid or spectral nudging
toward the driving model ([Nudging](NUDGING.md)) keeps the synoptic flow on
track over a 48 h forecast. Spectral nudging above the boundary layer
(the example's 1500 m ramp) leaves the boundary-layer winds and wakes
free. That is the advised setting for multi-day forecasts. The standard
config leaves nudging off because it is a 48 h forecast from a fresh
analysis.

### Ensemble

`woof ensemble farm/forecast.toml --recipe wofs --members N` gives a
power distribution ([Ensembles](ENSEMBLE.md)). It has one limit on main:
the power diagnostic (`windfarm_turbines`) is refused during ensemble
member capture. Members still carry the scheme's per-cell `POWER` (and, with the preset
off, MAV's `TURBINE_POWER` / `FARM_POWER`), so take farm power from those, or run deterministic
members as separate `woof go` jobs.

### Backends and numerics

The config runs on CUDA and on Metal (`metal-woof`) without change.
Correct mode is the default and fixes the documented WRF 4.7.1 quirks; use
it for forecasting. Exact mode (`GPUWM_WRF_EXACT=1`) runs WRF's arithmetic
word for word. Use it only when you need parity with a WRF run
([Configuration](CONFIGURATION.md)).

### Limits on main

- Wind farms are refused on `[tiles]` streamed domains and on moving or
  spawned nests. The farm nest must be a fixed nest.
- The power diagnostic is refused for `[tiles]`, ensemble member capture
  and nest relocation.
- MAV and Fitch are grid parameterizations. Below about 500 m, rotors
  cover a large part of a cell and the sub-grid assumption fails. Use LES
  or an actuator-disk model there, not `--variant heavy`'s 0.5 km nest.
- Power is ideal aerodynamic power from the curve. It does not model
  availability, curtailment, icing or electrical losses.

## Measured

### Case

- **Farm.** A synthetic farm (`python -m tools.windfarm_synthetic`) of
  5 x 8 GE 3.4-137 turbines: 3.4 MW each, 110 m hub, 137 m rotor. They are
  spaced 7D (959 m) east-west by 5D (685 m) north-south, 136 MW in all,
  centred on 40.10 N, 104.80 W on the Colorado plains.
- **Forecast.** 24 h from ERA5 (ARCO) at 2015-04-15 00 UTC, a windy
  spring day. The model wind at 100 m over the farm averaged 9.1 m/s and
  blew mostly from the south (S 54%, SW 19%, SE 11%). That puts the wake
  down the 5-deep rows.
- **Settings.** The configs are the ones `woof windfarm standard` writes,
  re-timed to the case. Two hub-wind sites were added at 60 s sampling:
  the farm centre, and NOAA's BAO tower (40.050 N, 105.004 W, about 20 km
  west-south-west of the farm).
- **Hardware.** CUDA on an RTX A6000 (pb), with `--products none`. The
  card and host were shared with other jobs, so the GPU sat at 100%
  utilisation from other work, with a load average of 20-50. Treat wall
  times as upper bounds; they are not isolated benchmarks.

### Power and cost

Energy is the 24 h integral of `POWER_FARM_MEAN` (the power diagnostic,
15 min on the farm nest), over 136 MW rated.

| Run | Farm nest | Levels | Scheme | Farm energy, MWh | CF | Wake loss vs same grid, no farm | Forecast wall, s per forecast hour | Peak GPU, MiB |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| standard, no farm | 1 km | 70 | off | 2236.9 | 0.685 | -- | 99.1 * | 7052 |
| **standard** | 1 km | 70 | **mav** | **2030.3** | **0.622** | **9.2%** | 106.8 * | 7070 |
| standard | 1 km | 70 | fitch_wrf | 2025.1 | 0.620 | 9.5% | 84.6 | 7084 |
| cheap | 3 km | 49 | mav | 1980.2 | 0.607 | 8.9% | 22.5 | 4056 |
| heavy | 0.5 km | 80 | mav | 1921.9 | 0.589 | 13.4% † | 137.7 | 8172 |
| standard, `windfarm_tke_factor = 1.0` | 1 km | 70 | mav | 2034.5 | 0.623 | 9.0% | 71.5 | 7070 |

† Against heavy's own 1 km nest, which carries no farm and has the same
80-level column (2220.5 MWh).

\* std-off and std-mav ran concurrently on the same card, so each slowed
the other. The `tke_factor = 1.0` MAV run, which differs from the standard
only in one scalar, ran alone at 71.5 s per forecast hour; take that as
the standard config's cost on a shared A6000. Woof's matched measurement on an isolated card is the cost
reference: the MAV hook costs 2.044x Fitch, which is 1.015x for the whole
step ([Wind farms](../wind-farms.md#wrf-input)).

The wake builds down the rows in the southerly flow. This is the mean
power per row of 8 turbines, as a fraction of the same row without the
farm (standard, 1 km):

| Row (south to north) | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mav | 0.970 | 0.935 | 0.887 | 0.887 | 0.859 |
| fitch_wrf | 0.970 | 0.933 | 0.884 | 0.884 | 0.855 |
| cheap (3 km), mav | 0.924 | 0.924 | 0.859 | 0.859 | 0.861 |
| heavy (0.5 km), mav † | 0.942 | 0.897 | 0.860 | 0.824 | 0.803 |
| mav, `windfarm_tke_factor = 1.0` | 0.969 | 0.934 | 0.889 | 0.889 | 0.865 |

At 1 km, rows 3 and 4 fall in the same grid row (685 m spacing). At 3 km,
pairs of rows share a cell. The grid then smears the wake: the front rows
lose too much and the rear rows too little.

What the runs show:

- **1 km against 3 km.** The total loss is about the same (9.2% against
  8.9%). The 3 km nest puts it in the wrong turbines: front rows lose 7.6%
  instead of 3% and rear rows the same as the middle. Per-turbine and
  per-row power, which you need for availability and curtailment
  decisions, needs the 1 km nest. The cheap variant costs about a quarter
  as much and suits a farm-total forecast on a small card.
- **1 km against 0.5 km.** The heavy variant resolves every row, and
  its loss is larger (13.4%). Most of the extra loss is in the front row:
  the front row loses 5.8% at 0.5 km against 3% at 1 km, yet nothing is
  upwind of it. That loss is the turbine's own drag, which slows the wind
  in its cell. A smaller cell concentrates the same drag, so the deficit
  the power diagnostic reads grows as dx shrinks. This is the known limit
  of grid-cell wind-farm schemes once the cell approaches the rotor scale
  (Fitch et al. 2012; Tomaszewski & Lundquist 2020). Heavy costs 1.3-1.9x
  the standard run. Its column (80 levels, `dzbot` 10 m, stretch 1.08)
  changes the no-farm 1 km energy by only 0.7%. So 1 km with the
  standard column is the right default; heavy is a sensitivity run and
  not more accurate.
- **TKE factor.** `windfarm_tke_factor = 1.0` (no Archer et al. 2020
  correction) gives 0.2% more energy than 0.25. The extra TKE mixes the
  wake out a little faster (the back row is 0.865 against 0.859). This
  windy, mostly well-mixed day is not sensitive to it; a stable night
  would be more so. The standard keeps WRF's 0.25.
- **MAV against fitch_wrf.** At 1 km the two agree to 0.3% on farm energy
  and to 0.004 on every row. This farm's spacing puts at most two turbines
  in a cell. MAV differs from Fitch only by its wakes inside a cell, and it
  is the scheme that stays correct when spacing is tighter than the grid
  (Ma et al. 2022). We keep MAV as the default because it costs 1.5% of
  the step. Choose `--scheme fitch_wrf` to run WRF 4.7.1's own Fitch word
  for word. Upstream's `fitch` with induction (`windfarm_fitch_version =
  "wrf_480"`) costs 1.28x the Fitch hook and is not measured here.
- **Diagnostic against MAV's own power.** A 6 h Metal run kept all output
  (preset off). In it MAV's `FARM_POWER` averaged 135.62 MW and the power
  diagnostic's `POWER_FARM` averaged 133.07 MW, so MAV's own power was
  1.9% higher. Both read the same model state. The diagnostic reads each
  curve at the cell-mean wind, and that wind already includes the cell's
  own drag. MAV reads its turbines from its own wake model. No observation
  here says which is closer to metered power. The standard config
  publishes the diagnostic, because the `windfarm` preset carries it and
  it works the same with every scheme (and on hex). Leave the preset off
  if you also want MAV's own `TURBINE_POWER` / `FARM_POWER`.
- **Backends.** Metal runs the same config. On an Apple M3 Max (128 GB), a
  6 h standard MAV run took 1189.9 s of forecast, or 198 s per forecast
  hour, with a peak process RSS of 6.0 GiB of unified memory. The farm
  power over those 6 h agrees with CUDA to 0.01%: a mean of 132.004 MW
  against 132.016 MW.

### Hub-height verification

The only hub-height observations near the case are from NOAA PSL's
Boulder Atmospheric Observatory tower (100 m, 2015). They are hourly means
and exclude the first 6 h of spin-up, leaving 18 h.

| Nest at BAO | Bias, m/s | RMSE, m/s | r | Observed mean, m/s |
| --- | ---: | ---: | ---: | ---: |
| 1 km (standard) | +0.72 | 3.99 | 0.44 | 6.81 |
| 3 km (cheap) | +0.10 | 3.72 | 0.49 | 6.81 |

BAO is in rolling terrain 20 km upwind of the farm, so the farm does not
reach it, and every standard run (mav, fitch_wrf, off) scores the same.
The scores mostly measure the ERA5 forcing: 6-hourly boundaries at 0.25
deg miss the timing of this day's frontal wind shifts. They are not a
verification of the wake scheme, and they do not justify choosing 3 km
over 1 km. This page has no wake verification of its own. No public
turbine-level SCADA or nacelle-lidar data were available for this case.
The AWAKEN case in [Wind farms](../wind-farms.md) is woof's only farm-power
verification. There, the Fitch turbines cut the matched farm-power RMSE
from 68.45 to 28.62 MW.

HEX

## References

- Archer, C. L., Wu, S., Ma, Y. and Jiménez, P. A. (2020). Two corrections
  for turbulent kinetic energy generated by wind farms in the WRF model.
  *Mon. Wea. Rev.* 148, 4823-4835.
- Fitch, A. C., Olson, J. B., Lundquist, J. K., Dudhia, J., Gupta, A. K.,
  Michalakes, J. and Barstad, I. (2012). Local and mesoscale impacts of wind
  farms as parameterized in a mesoscale NWP model. *Mon. Wea. Rev.* 140,
  3017-3038.
- Lee, J. C. Y. and Lundquist, J. K. (2017). Evaluation of the wind farm
  parameterization in the Weather Research and Forecasting model (version
  3.8.1) with meteorological and turbine power data. *Geosci. Model Dev.*
  10, 4229-4244.
- Ma, Y., Archer, C. L. and Vasel-Be-Hagh, A. (2022). The Jensen wind farm
  parameterization. *Wind Energ. Sci.* 7, 2407-2431. (The MAV scheme, WRF
  `windfarm_opt = 2`.)
- Siedersleben, S. K. et al. (2018). Evaluation of a wind farm
  parametrization for mesoscale atmospheric flow models with aircraft
  measurements. *Meteorol. Z.* 27, 401-415.
- Siedersleben, S. K. et al. (2020). Turbulent kinetic energy over large
  offshore wind farms observed and simulated by the mesoscale model WRF
  (3.8.1). *Geosci. Model Dev.* 13, 249-268.
- Tomaszewski, J. M. and Lundquist, J. K. (2020). Simulated wind farm wake
  sensitivity to configuration choices in the Weather Research and
  Forecasting model version 3.8.1. *Geosci. Model Dev.* 13, 2645-2662.
- Volker, P. J. H., Badger, J., Hahmann, A. N. and Ott, S. (2015). The
  Explicit Wake Parametrisation V1.0: a wind farm parametrisation in the
  mesoscale model WRF. *Geosci. Model Dev.* 8, 3715-3731.
