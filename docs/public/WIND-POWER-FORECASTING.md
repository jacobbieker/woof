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

## Hex: the same forecast on a variable-resolution mesh

Hex runs the standard config as a limited-area cut of a variable-resolution
Voronoi mesh, centred on the farm. Two rows of `woof hex regional` carry it:

```sh
woof hex regional --row windfarm-1km --point 40.10,-104.80 --cycle 2015-04-15T00 \
    --forecast-arg=--physics=wind_farms=/abs/path/farm/turbines.csv
woof hex regional --row windfarm-3km ...    # the cheap variant
```

The turbine table is the same CSV the WRF config reads. The row refuses to
plan without `--physics=wind_farms=...`, so a farm row never runs without
its turbines. No other row, and no default, changes. The rows sit in
`woof/hex/data/countries.v1.json` (`limited_area`); their columns sit in
`woof/hex/data/countries/windfarm-l{70,49,80}-v1.json`.

`woof go` with `engine = "hex"` does not yet accept `wind_farms` or a
vertical override, so the preset lives on `woof hex regional` and not on
`woof windfarm standard`.

### The configuration

| Knob | Hex standard (`windfarm-1km`) | Why |
| --- | --- | --- |
| Mesh | A variable-resolution cut: 1 km cells held 60 km around the point, grading by halving steps (geometry 1: an 18-cell ramp per step, ring factor 3) to 128 km, cut at 480 km (`cull_pad_scale = 8`). 26,102 cells; smallest cell spacing 792 m; 6 s step. | The farm sits in uniform 1 km cells, as on the WRF 1 km nest, with at least 50 km of 1 km flow upwind in every direction. The grading replaces the 12 / 3 km parents: the cut reaches 480 km so the boundary is far from the farm, at about a quarter of the cells of a uniform 3 km ring. |
| Regional or global | Regional (a cut with lateral boundaries from the analysis source) | A global VR mesh with the same 1 km core needs 45k-75k cells and steps every coarse cell at the 6 s fine step; the regional cut needs 26k and takes hourly boundaries. Global VR needs no boundary data, which matters only when no global forecast is to hand. For an operational farm forecast the regional cut is cheaper by 2-3x. |
| Cell size and the scheme | 1 km (7.3 rotor diameters); 3 km cheap; 500 m heavy is experimental | Fitch-type drag assumes the rotor is sub-grid. 1 km cells (about 7 D) hold 1-2 turbines each in this farm. At 500 m (3.6 D) the rotor is a large share of the cell and of the layers it spans, and the assumption weakens: use it for sensitivity, not as the operational default. |
| Vertical | The WRF standard's column exactly: 70 levels, `dzbot` 12 m, `dzstretch_s` 1.15, `dzstretch_u` 1.1, `max_dz` 1000 m, top 19.86 km (`windfarm-l70-v1.json`, the `woof.energy.vertical` `wind_energy_column` interfaces); Rayleigh damping above 15 km | The same 10 layers below 250 m as WRF (interfaces at 11.9, 25.6, 41.3, 59.3, 79.9, 103.7, 130.9, 162.0, 197.8, 238.7 m), so the 137 m rotor spans the same layers on both engines. Cheap: 49 levels with the same lowest 10 layers. Heavy: 80 levels, `dzbot` 10 m, `dzstretch_s` 1.08 (14 layers across the rotor). |
| Physics | Thompson, MYNN 2.5 over the MYNN surface layer, Noah-MP, RTE-RRTMGP LW/SW every 600 s, no cumulus, no orographic drag (`arwen_thompson_column` with overrides) | The WRF standard's selection, on hex's engine seam (mp 8, PBL 5, sfclay 5, LSM 4, radiation 4). The 3 km row's radiation runs every 540 s, because 600 s is not a whole number of its 18 s steps. |
| Turbines | `fitch_wrf` with `windfarm_tke_factor = 0.25` | WRF's Fitch drag word for word, the scheme the WRF standard measured at 0.3% from MAV on this farm. |
| MAV | Not in the row; add `--forecast-arg=--physics=wind_farm_scheme=mav --forecast-arg=--physics=wind_farms=/abs/windturbines-mav.txt --forecast-arg=--physics=windfarm_ij=2 --forecast-arg=--physics=windfarm_wake_model=2 --forecast-arg=--physics=windfarm_overlap_method=4` on a tree with hex MAV (#938) | The caller's flags come after the row's, so they win. MAV takes WRF's turbine list format and needs `WOOF_RW_WIND_TABLE`. |
| TKE advection | Off | Hex's generic seam refuses `bl_mynn_tkeadvect = true`. This is the one physics difference from the WRF standard. |
| History | 15 min | The market period, as on WRF. |
| Output | The `power` field (the scheme's per-cell power) in each history frame, and the `windfarm_d01_<time>.nc` sidecar (`HexWindfarmPower`): REWS, power and CT per turbine and `POWER_FARM_MEAN` per frame, with the same variables as WRF's | The same diagnostic as WRF, so farm energy is computed the same way on both engines. MAV runs write `windfarm_mav_d01_<time>.nc`. Hex has no hub-site time series: tower verification reads the history wind at the nearest cell, interpolated to the height above ground. |

### Measured

The case, farm, ERA5 (ARCO) forcing and BAO tower are the WRF section's.
CUDA runs are on the same shared RTX A6000 (pb), with WRF and other jobs on
the card (median utilisation 89% during the standard run), so the
wall times are upper bounds. Wall per forecast hour is the forecast stage
(including start-up and the first frame) over the forecast hours. Peak GPU
is the run's own processes.

| Run | Cells (dt) | Levels | Scheme | Hours | Farm energy, MWh | CF | Forecast wall, s per forecast hour | Peak GPU, MiB |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **standard** (`windfarm-1km`) | 26,102 (6 s) | 70 | fitch_wrf | 24 | **2128.1** | **0.652** | 214.5 | 8390 |
| standard + MAV | 26,102 (6 s) | 70 | mav | 24 | 2228.0 * | 0.683 * | 165.0 ** | 8470 |
| cheap (`windfarm-3km`) | 8,217 (18 s) | 49 | fitch_wrf | 24 | 2092.3 | 0.641 | 39.2 | 2850 |
| heavy column (1 km, L80) | 26,102 (6 s) | 80 | fitch_wrf | 12 | 1283.9 (12 h) | 0.787 | 160.1 ** | 8836 |
| heavy (500 m, L80) | 33,691 (3 s) | 80 | fitch_wrf | -- | refused at start-up, see below | -- | -- | -- |
| standard on Metal (M3 Max) | 26,102 (6 s) | 70 | fitch_wrf | 4.75 of 6 | 0-4.75 h mean 131.00 MW, against 130.93 MW on CUDA (+0.05%) | -- | about 2470 (steady state) | 5.9 GiB peak RSS (unified) |

\* MAV on hex writes MAV's own power (`windfarm_mav_d01_*.nc`: `TURBINE_POWER`,
`FARM_POWER`), not the power diagnostic, so its energy is MAV's own power and not
`POWER_FARM_MEAN`. Both runs' per-cell `power` field in the history agrees to
0.1% (fitch_wrf 94.60 MW, MAV 94.68 MW mean).

\** The card was shared. The standard run's GPU sat at a median 89%
utilisation with WRF jobs beside it; the MAV and L80 runs at about 54%. So
the MAV and L80 runs are faster only because the card was quieter. The
standard run's steady rate between frames was 236 s per forecast hour.

The Metal run was stopped at 4.75 h of a planned 6 h to free the Mac's one
Metal slot. Its rate comes from its frame times (01:59 to 05:15 for 19
frames).

Mean power per row of 8 turbines (MW, 24 h, south to north; the flow was
mostly southerly, so row 1 is upwind):

| Row | 1 | 2 | 3 | 4 | 5 | Row 5 / row 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WRF, 1 km, fitch_wrf | 2.263 | 2.177 | 2.060 | 2.060 | 1.987 | 0.878 |
| hex, 1 km, fitch_wrf | 2.385 | 2.287 | 2.197 | 2.139 | 2.077 | 0.871 |
| hex, 1 km, mav (own power) | 2.530 | 2.363 | 2.288 | 2.252 | 2.171 | 0.858 |
| hex, 3 km, fitch_wrf | 2.279 | 2.208 | 2.145 | 2.134 | 2.131 | 0.935 |

On the 1 km WRF nest rows 3 and 4 share a grid row. Hex's Voronoi cells
do not line up with the rows, so all five rows differ.

BAO 100 m, hourly, after 6 h spin-up (the WRF section's 18 h). Hex has no
60 s hub-site series, so each hourly model value is the mean of the four
15-min history frames in the hour, read at the nearest cell and
interpolated to 100 m above its ground.

| Run | BAO cell | Bias, m/s | RMSE, m/s | r |
| --- | --- | ---: | ---: | ---: |
| hex 1 km (standard, fitch_wrf) | 40.051 N 105.000 W, 1583 m | +1.45 | 3.26 | 0.69 |
| hex 1 km (MAV) | same | +1.44 | 3.28 | 0.69 |
| hex 3 km (cheap) | 40.057 N 105.002 W, 1561 m | +0.63 | 2.44 | 0.81 |
| WRF 1 km (standard) | -- | +0.72 | 3.99 | 0.44 |
| WRF 3 km (cheap) | -- | +0.10 | 3.72 | 0.49 |

The observed mean is 6.81 m/s for every row. On the 12 h window (6-12 h),
the L80 column scores +1.92 / 3.43 / 0.05 against L70's +1.63 / 3.18 /
0.27, over only 6 hours.

What the hex runs show:

- **Hex against WRF.** Hex's standard forecasts 2128 MWh (CF 0.652)
  against WRF's 2025 MWh (CF 0.620) with the same scheme: 5.1% more. Hex's
  upwind row, inside the farm, makes more power than WRF's front row with
  no farm at all (2.385 against 2.334 MW), and hex is windier at BAO (bias +1.45 against
  +0.72 m/s). So the difference is mostly in the inflow, not the wake.
  Hex takes hourly ERA5 boundaries through its own graded ring; WRF takes
  6-hourly boundaries through 12 and 3 km parents. Hex's wind has the
  better timing at BAO (r 0.69 against 0.44; RMSE 3.26 against 3.99).
  As in the WRF section, these scores reflect the forcing and the terrain
  around BAO, not the wake scheme.
- **The wake.** Down the five rows hex loses 12.9% of the front row's
  power and WRF 12.2%. Hex's wake loss against a no-farm run is not
  measured: the power diagnostic attaches only when `fitch_wrf` is on, so
  a hex run without turbines writes no turbine power.
- **MAV against fitch_wrf.** The scheme's own per-cell power agrees to
  0.1%, as on WRF. MAV's own turbine power runs 4.7% above the fitch
  diagnostic (92.8 against 88.7 MW; WRF measured 1.9%), and MAV puts a
  steeper decline down the rows (0.858 against 0.871). Keep `fitch_wrf` in
  the row and add MAV by the flags above where wakes inside a cell matter.
- **3 km against 1 km.** As on WRF, the total is close (2092 against 2128
  MWh, 1.7% apart), but the 3 km cut smears the wake: the back three rows
  produce the same power. The cheap row costs about a fifth of the
  standard and suits a farm-total forecast.
- **The column.** 80 levels (14 rotor layers) against 70 move the 12 h
  farm power by 0.17% (106.99 against 107.17 MW) and each row by at most
  0.016 MW. The L70 column is enough for this farm.
- **500 m.** The 500 m cut (33,691 cells, 3 s step) stopped before its
  first step: the forecast reads the orographic statistics even with
  orographic drag off, and `ol4` was non-finite in 10,076 of the cut's
  cells. That is a static-field defect at sub-km cells, not a limit of the
  scheme. At 500 m a cell is 3.6 rotor diameters, where Fitch-type drag
  starts to break its own sub-grid assumption, so the heavy variant stays
  experimental on both engines.
- **Cost.** Hex's standard takes about 2.5x WRF's forecast wall on the
  same shared card (214.5 against 84.6 s per forecast hour) and 8.2 GiB
  against 7.1 GiB, from one 26k-cell mesh with no nests. The cheap row
  takes 39 against WRF's 22.5 s per hour. Metal runs the standard about
  10x slower than CUDA on an M3 Max but gives the same farm power (+0.05%).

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
