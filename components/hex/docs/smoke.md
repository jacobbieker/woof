# Wildfire smoke

`--smoke` runs NOAA's smoke scheme (the one in NOAA's RRFS on MPAS) on the GPU, with real fires seen by satellite. It is
experimental and off by default.

```sh
woof hex regional --point 45.5,-113.1 --source hrrr --cycle 2026-08-12T20 --hours 6 --work-dir my-region \
    --physics-suite hrrrv5 --smoke
```

The same flag works on `forecast`, `country`, `mesh-plan --run` and every other command that runs a forecast.

## What it does

1. It turns the scheme on with the settings NOAA's RRFS workflow uses: plume rise, dry and wet deposition and settling
   on, one smoke tracer. `--physics KEY=VALUE` still changes any of them, for example `--physics plume_alpha=0.1`.
2. It fetches the RAVE fire files (NOAA, public domain, hourly, 3 km, about 5 MB each), adds each fire to the mesh cell
   it lies in, and writes one small file for each hour to `forecast/smoke-fires/`. The downloads are not kept.
3. It puts each hour's fires into the scheme as the forecast reaches that hour. `smoke-fires.json` in the same folder
   says which RAVE hour each forecast hour read.

A forecast cannot know the fires after its start, so each hour reads the same hour of the day before the start, again
for each further day. That is NOAA's own choice for its forecasts. For a past case, `--smoke observed` reads the hour
itself. An hour RAVE published no file for reads the same hour one day earlier, up to three days back; if there is none,
the fires of the hour before stay. The run says so in both cases.

The run prints how much is burning before it starts:

```text
SMOKE on: fires of RAVE 2026-08-11 20 UTC, 60 of 9318 cells burning, 28169 MW
```

## What comes out

The history files hold `PM2_5` (ug m-3, every level), `aod550`, `vis`, the fire power `frp_out` (MW) and the plume's top
and base level (`max_bb_plume`, `min_bb_plume`), the smoke itself, `smoke_fine`, and two planes made for maps:
`smoke_surface_concentration` (ug m-3, the lowest level) and `smoke_column_mass` (kg m-2, the whole column). The run's
own maps include both.

## Where it runs, and where it does not

- On the `hrrrv5` suite. Another suite is refused while the run is planned, before anything is downloaded.
- Over North America, which is what RAVE covers.
- On one card or on several cards of one machine (`--samehost-devices`), on a mesh that stays where it is. The
  forecast's own process fetches and maps each hour once; every card takes the fires of its own cells, and the two
  smoke planes are gathered into the one history file.
- Each forecast hour burns its own hour of RAVE: the emission and the height of the plume change on the first step of
  the hour. NOAA's code makes that change on the step before, when the fires of the hour before are still in, so there
  every hour after the first burns the hour before it; `--numerics strict` keeps NOAA's words.
- Rain takes smoke out of cloud at the rate the cloud water turns to rain. NOAA's code takes it out of clear air as
  well, and more of it the shorter the step; `--numerics strict` keeps that.
- Smoke that is already in the air at the start, and smoke that arrives through the edge of a region, are not there:
  every run starts clean.
- Dust is in the same scheme. It is off unless you turn it on, as below.

## Dust

Wind raises dust where the soil allows it. The scheme reads the soil from a file made for the run's mesh:

```text
woof hex dust-file --show
woof hex dust-file --mesh init.nc --output dust.init.nc
```

The first prints what would be downloaded, how large it is (59 MB, once) and under which terms. The second downloads it
and writes the file for any mesh, global or a region. It then prints the options that
turn dust on, to add to `woof hex forecast`; they are the settings of NOAA's RRFS workflow. With `--smoke` as well, give
`num_chem=3` in place of 2.

- The soil data is NOAA's FENGSHA input of 2022, version 3.2: 0.1 degree, the whole globe, and a drag partition (how much
  of the wind reaches the soil) for each month, which the run interpolates to its date. `--input` takes another FENGSHA
  file of your own.
- Each cell gets averages over its own area. By default the sediment supply times area is kept: on a global mesh the command stops
  if the total differs from the source's by more than one part in a million, on a region if a cell is not covered exactly
  once. Source points without sand, clay or a wind threshold (1.5% of the supply) cannot raise dust and are left out. Sand, clay, wind threshold and drag are
  averaged over the part of the cell that can give dust. NOAA's own tool takes the four nearest source points instead.
- The dust comes out as `dust_fine` and `dust_coarse`. `PM2_5` counts the fine part with the smoke; `PM10`, as NOAA's code
  fills it, holds the coarse part alone.
- `--stream-input`, which hands the file to the run, works on one card.
- Averages raise too little dust, because the best sources inside a cell are smoothed away. With the scheme's dry-soil
  formula and one friction velocity everywhere, April soil on 13 km cells over North America gave 53% of the dust of the
  source points taken one by one at 0.5 m/s, 68% at 0.7 and 77% at 1.0. Interpolating between the four nearest points gave
  59%, 71% and 80%. On 240 km cells over the globe the averages gave 65% to 79%, the four points 91% to 93%. `dust_alpha`
  scales the flux; compare with observations before you trust totals.
- `--conserve dust` makes up for that loss. It fits supply, wind threshold and drag, so that over dry soil each cell raises
  the dust of its source points in strong wind and, summed over the twelve months, at one friction velocity
  (a cell that cannot do both gets up to a fifth too much in strong wind): `--reference-ustar`, 0.7 m/s if not given, which the file records. By the same measure, 13 km cells then gave 55% at
  0.4 m/s, 74% at 0.5, 98% at 0.7, 106% at 1.0 and 104% at 1.4; 240 km cells gave 53%, 76%, 100%, 106% and 103%. The fields
  are then no longer averages (the supply can pass 1), and they assume `dust_gamma` is 1. No forecast has been compared
  with observations for either form.

The simpler tracer option of `woof hex global --chemistry-config` is a separate path: see
[chemistry transport](chemistry-transport.md) and [chemistry sources](chemistry-sources.md).
