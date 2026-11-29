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
