# Wind farms

Opt-in Fitch turbine forcing removes momentum and adds turbulence inside the
GPU MYNN step. A 24-hour, 3 km Oklahoma forecast starting 24 August 2023 at
00 UTC reduced matched farm-power RMSE from 68.45 to 28.62 MW and hub-wind
RMSE from 1.589 to 1.345 m/s against AWAKEN observations. Afternoon power
remained too low, and the upper rotor-layer shear was still wrong. This is
one case, not a general forecast-skill claim.

For an operational farm-power forecast, start from
[the standard configuration](public/WIND-POWER-FORECASTING.md):
`woof windfarm standard turbines.csv` writes it, with the nest ladder,
rotor-resolving column, TKE corrections, wake scheme and outputs chosen and
measured there.

## Run

Use an existing forecast configuration with MYNN (`bl_pbl_physics = 5`) and
an every-step PBL (`bldt = 0`):

```sh
woof go forecast.toml --wind-farms uswtdb --outdir farm-forecast
woof go forecast.toml --wind-farms /data/turbines/windturbines.txt --outdir custom-farm
```

The first command fetches and caches the US Wind Turbine Database and decodes
it with `rw-wind-table`. Each domain, including nests, selects its own
interior turbines. The forecast year filters commissioning years; a current
inventory does not reconstruct retirements or within-year commissioning.
Rows without usable capacity are excluded and counted in the input receipt;
missing hub or rotor geometry uses the declared generic class and is marked
as imputed in the turbine table.
`WOOF_WIND_CACHE` chooses the input cache. Custom geographic tables work
worldwide. Empty domains add no forcing.

For TOML or Python, set `wind_farms` on the shared/domain run configuration
or `RunConfig`, respectively. `windfarm_tke_factor` defaults to 0.25.
The rotor must lie inside the vertical grid and its hub must be above the
lowest mass level. Other PBL schemes are refused because their TKE carriers
are not coupled. A held PBL tendency is refused because it would repeat drag
without the matching TKE source. Runs without the option retain their fields.

## WRF input

Set `windfarm_opt = 1` in `&physics`, with `bl_pbl_physics = 5`, and place
`windturbines.txt` (or, with `windfarm_ij = 1`, `windturbines-ij.txt`)
beside `namelist.input`. Import the pair normally; the import selects
`fitch_wrf` (below), WRF's own scheme:

```sh
woof import-namelist namelist.wps namelist.input --output forecast.toml
```

Each turbine row is `latitude longitude type_number`, optionally followed by
a farm identifier. Put `wind-turbine-N.tbl` beside it for each type. The type
file contains the curve row count, then hub height (m), rotor diameter (m),
standing thrust coefficient and rated power (kW), followed by rows of wind
speed (m/s), thrust coefficient and power (kW). The native decoder checks the
table and includes every referenced curve in its identity. `windfarm_opt=2`
selects the native MAV wake and momentum/TKE coupling. It is a named opt-in,
never a default. Its full forecast hook costs **2.044114x Fitch** (0.173957
versus 0.085101 ms per call) on a matched, interleaved three-hour forecast
with eight native-table turbines, 179 warm calls per arm and the same RTX PRO
6000 and commit. The warm whole-step ratio is 1.014971x.

MAV adds the native 50 by 50 GM disk integration and the 24-node XA
quadrature (`module_wind_mav.F:686,1265`), which Fitch lacks. The retained
Nsight Systems profile and same-layout causal control attribute added
work to these quadratures: removing only wake graph/quadrature work costs
0.9107x Fitch while keeping the 28 rotor arms and three launches. That
control is diagnostic and is never installed. It does not establish an
irreducible lower bound. Evidence is indexed in the lane report
`<reports>/WRF-PORTS-2026-11-01/spd-windfarm.md` and the
[forecast receipt](evidence/retime-20261102/windfarm-summary.json). The new
pinned GNU 13.3 WRF 4.7.1 real replay has zero differences in 516,840 words;
its inputs and references are retained under
`datasets/paper/wrf-ports/spd-retime-rad-cu/windfarm/`.

## WRF v4.7.1's Fitch scheme word for word (`fitch_wrf`)

`wind_farm_scheme = "fitch_wrf"` runs WRF v4.7.1's `windfarm_opt = 1`
(`phys/module_wind_fitch.F`) word for word instead of the GPU Fitch above:
the kernel (`woof/core/kernels/windfarm_fitch.cu`) is held to WRF's own
Fortran by `tools/windfarm_fitch_wrf471_oracle`, the turbine list is read as
`init_module_wind_fitch` reads it (`tools/windfarm_reader_wrf471_oracle`),
and lat/lon turbines are placed with WRF's own `llij` map code
(`tools/windfarm_layout_wrf471_oracle`). It reads its turbines from
`wind_farms` (per domain or shared), and WRF's file name says how:

- `windturbines.txt`: `lat lon type` rows (WRF's `windfarm_ij = 0`);
- `windturbines-ij.txt`: `i j type` rows, 1-based mass indices (WRF's
  `windfarm_ij = 1`);
- a woof turbine table (`.csv`, `.geojson` or a sites.v1 `.json`), whose
  curves come from the turbine library (`woof windfarm layout` prints the
  placement).

```toml
[[domain]]
grid_id = 1
wind_farm_scheme = "fitch_wrf"
wind_farms = "windturbines.txt"
```

It requires MYNN (`bl_pbl_physics = 5`) and, like WRF, adds the TKE source
into MYNN's QKE alone with the model time step as `DT` (so `bldt > 0` is
admitted, as in WRF). `windfarm_tke_factor` scales it. Checkpoints and
fingerprints bind the list's bytes and its tables' (or the library's).
`woof import-namelist` writes `fitch_wrf` for a namelist with
`windfarm_opt = 1`, on each domain it is on, with the `windturbines.txt` or
`windturbines-ij.txt` beside `namelist.input`. On hex it runs on WOOF's
physics (`--physics wind_farm_scheme=fitch_wrf --physics wind_farms=FILE`),
each Voronoi column's own area taking WRF's `dx*dx`; there POWER is the
history field `power`, and a woof turbine table also writes per-turbine
power beside every frame.

## MAV and the V3.5 legacy scheme on hex

Hex also runs MAV and WRF V3.5's `windturbines_spec` scheme on the same
generic column seam, with MYNN as the PBL:

```sh
woof hex ... --physics-suite rrfs_v2_dev \
  --physics wind_farm_scheme=mav --physics wind_farm_table=windturbines.txt \
  --physics windfarm_ij=2 --physics windfarm_wake_model=2
woof hex ... --physics-suite rrfs_v2_dev --physics windturbines_spec=windspec.txt
```

Each turbine goes to the cell whose centre is nearest. A turbine outside the
mesh or in a boundary column is refused by name. Each column divides the
drag by its own area, in the place of WRF's `dx*dx`. At `area = dx*dx` the
cell kernels give the WRF kernels' words, so a square-grid farm and the
same farm on a hexagonal lattice of equal cell area give the same
per-turbine power.

MAV's wake graph comes from the turbines' physical positions, as in WRF:
each farm's UTM east/north, with hub winds earth-relative. So the wake
geometry does not depend on the mesh. MAV needs latitude/longitude rows
(`windfarm_ij = 2`), with `wind-turbine-N.tbl` beside the list. MAV writes
`power` and a per-turbine `windfarm_mav_d0N_<time>.nc` beside each frame.

The legacy scheme reads a `windspec` file and writes no POWER, as V3.5
does. Its heights are the mesh's own interface heights. Two things are
refused by name because a mesh has no i/j: `windturbines_spec = ideal` with
its `td_*` keys, and MAV with `windfarm_ij = 1`.

## History and interpretation

`POWER` is grid-cell power in W. `TURBINE_POWER`, `TURBINE_HUB_WIND`,
`FARM_POWER` and `FARM_HUB_WIND` carry individual and farm diagnostics;
`WIND_TKE_SOURCE` and `WIND_TKE_SOURCE_MAX` carry the TKE source in m2/s3.
The run receipt records turbine and farm order, input identity and
options. Inventory curves are drawn at 1.225 kg/m3 and read at the wind of equal
power in the model's air (IEC 61400-12-1), so a farm above its rated wind makes
its rated power at any elevation. Native WRF tables are read the same way by
the WRF 4.8 Fitch scheme (the default). `WOOF_WIND_AIR_DENSITY=0`, strict
numerics, `physics.mode = "exact"`, the WRF 4.7.1 pin and the MAV scheme keep
WRF's power, that of 1.225 kg/m3 air everywhere.
Power is an ideal aerodynamic diagnostic, not metered generation:
availability, curtailment and electrical losses are not modeled. Generic
inventory curves are not certified manufacturer curves.

The demo used 6,944 turbines in 1,120 occupied columns and 25 hourly frames.
Eighty-five turbines matched the SCADA inventory, with 80 to 85 reporting
at each time. The same available subset was scored in both arms; three
documented shutdown turbines were excluded independently of the forecast.
Power scores use the same reference-density curve calculation for ON and
OFF. Lidar 90 m RMSE improved from 1.455 to 1.309 m/s at A1 and 1.622 to
1.342 m/s at H. Surface-station changes were small. Overnight wake deficits
were distinct, weakened after daytime mixing, and rotated with the wind.
Late southeast convective differences are not interpreted as turbine wakes.

The final 5,760-step run, with an 8 GiB allocator limit, took 241.75 s ON
and 329.81 s OFF including asynchronous history I/O on an RTX 5090.
The card was shared for 96.9 s ON and 274.4 s OFF, so that difference is
not an isolated kernel-overhead measurement or evidence of a speedup.
OFF matched the pre-feature engine in all 3,007,269,469 checked history
words across all 25 frames. ON matched the run used for the observation
scores and maps in all 3,089,611,319 checked history words.

A separate first-hour stage profile on an RTX 4090 used the same 151 x 151
x 69 case, with an 8 GiB allocator limit. The first ten step samples and
first radiation call were excluded from the warm averages. These CUDA-event
spans are instrumented measurements; nested rows must not be added together.

| Stage | OFF, ms/call | ON, ms/call |
| --- | ---: | ---: |
| Whole step | 37.646 | 37.495 |
| Non-microphysics physics | 12.747 | 12.659 |
| MYNN, including turbine forcing | 8.367 | 8.385 |
| Microphysics | 1.888 | 1.885 |
| Surface layer | 0.555 | 0.536 |
| Noah land surface | 0.100 | 0.099 |
| Radiation, once per 48 steps | 173.806 | 170.787 |
| Fitch kernel call | absent | 0.157 |

The turbine call is about 0.42% of the measured ON step. The small difference
between overall step averages is not evidence that turbine forcing makes
the model faster. Legacy RRTMG workspace sizing honors the allocator limit;
this changes chunk width, not the per-column equations.

## Sources and licenses

- Fitch equations and WRF table layout: WRF `phys/module_wind_fitch.F`,
  public domain as distributed by NCAR/UCAR. The complete notice is retained
  in `tools/wind_fitch_oracle/NOTICE.txt`.
- USWTDB: USGS, American Clean Power Association and Lawrence Berkeley
  National Laboratory, CC0-1.0, DOI `10.5066/F7TX3DN0`;
  <https://energy.usgs.gov/uswtdb/>. Attribution and source digest travel
  with the decoded input.
- Generic turbine curves and GPU implementation: original Apache-2.0 code.
- Demo forcing: NOAA HRRR open government data. Verification: AWAKEN SCADA
  and profiling lidar from the public model-comparison benchmark
  (<https://awaken-benchmark.readthedocs.io/en/latest/phase3.html>, benchmark
  DOI `10.1088/1742-6596/2767/9/092034`). The benchmark does not state a blanket
  SCADA redistribution license; raw observations are never bundled. NOAA
  surface and sounding observations are distributed by IEM. No observation-
  derived curve fitting was used.

See `examples/wind-farms/README.md` for the demo configuration and commands.
