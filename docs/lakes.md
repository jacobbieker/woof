# Lakes

None of the lake options are on by default. Each one changes the forecast
wherever the domain has lakes. The default WRF route keeps WRF's lake
treatment: lakes are water points, with the skin temperature the forcing gives
them, and GLSEA (`lake_state_source = "auto"`) wherever it covers.

## Recommended settings

On the WRF route (`[model] engine = "wrf"`), where lakes matter to the
forecast, run with both of these:

```toml
[static.highres]
enabled = true
cache_root = "/data/highres-cache"
fields = "lakes"     # lake extent from 100 m land cover
```

```text
woof go forecast.toml --lakes clm     # downloads lake_depth itself if the tree lacks it
```

They stay opt-in because they change the forecast. `--lakes clm` is refused
on hex; the hex lake routes are under [Hex](#hex). What they did on the
cases we scored:

- **Alps, 1 km, 24 h (25 SMN stations within 3 km of a lake shore and below
  1000 m, CUDA and Metal agree to 0.01 K).**

  | run | shore T2 bias / RMSE (K) | shore 10 m wind bias / RMSE (m/s) |
  |---|---|---|
  | defaults | +1.66 / 2.34 | +1.01 / 1.86 |
  | `--lakes clm` | +0.49 / 1.45 | +0.67 / 1.55 |
  | `--lakes clm` + `fields = "lakes"` | +0.43 / 1.49 | +0.57 / 1.44 |

  `--lakes clm` gives most of the T2 gain. Adding `fields = "lakes"` lowers
  the T2 and wind bias and the wind RMSE further, and moves the T2 RMSE by
  +0.04 K, within the run-to-run noise of this sample. It also corrects the
  lake extent: the 480 WPS lake cells above 2000 m (glacier and rock) became
  8 real reservoirs. Stations far from the lakes and high stations moved by
  less than 0.05 K.
- **Great Lakes lake-effect snow, 3 km, 48 h (Buffalo, 17 Nov 2022, against
  MRMS; `--lakes clm` only, `fields = "lakes"` not scored here).** Here
  `--lakes clm` makes the snow worse: the Erie lee mean rises to 31.9 mm
  against 28.6 mm with the defaults and 27.9 mm observed, and the caveats
  below come from this case. Weigh it before turning on `--lakes clm` for
  lake-effect snow.

- **Great Lakes on the hex MPAS-suite route (3 km fine over r250 km, 24 km
  background, 28,309 cells, dt 18 s, same case and scoring, hex-valid mask).**
  CUDA (RTX A6000, main 7d4f83774): the lake model off gives Erie/Ontario lee
  means 30.1/28.0 mm and a flat lake skin temperature (8.76/9.13 C, the GFS
  skin, since R2 lakes start from skin temperature); `--physics
  config_clm_lake_backend=hex-cuda` gives 35.2/31.6 mm and cools Erie to
  7.03 C at +24 h and 5.91 C at +48 h (GLSEA 9.37 and 8.71), about 1.75 K per
  24 h, as the WRF CLM lake does. The 50 mm FSS falls from .71/.81/.86 to
  .58/.69/.76. The lake model over-cools and over-intensifies lake-effect
  snow on both routes. Metal (Apple silicon, main 8ddb98104 + the facade
  address-index fix): lake off 30.07/27.98 mm, FSS50 .71/.80/.86, skin flat
  8.76/9.13 C; CLM lake 35.28/31.34 mm, FSS50 .58/.68/.75, Erie 7.03/5.91 C
  and Ontario 7.34/6.63 C at +24/+48 h. That is CUDA's result to within
  0.25 mm and 0.01 K (the two backends' words differ, so the weather
  decorrelates a little). Wall time is 3,522 s and 3,812 s for the 48 h
  (dycore 0.25 s per step, flat over 9,600 steps).

Caveats:

- **The Great Lakes cool too fast.** Over 48 h the CLM lake cools Erie by
  3.3 K where GLSEA shows 1.5 K (2.2 times as fast), and Ontario by 2.9 K
  against 1.0 K (2.9 times). This is WRF's CLM lake behaviour, confirmed
  over the full 48 h against native WRF 4.8.1 (dmpar gfortran build,
  `sf_lake_physics = 1`, same GFS met_em, same namelist physics, dt 18 s,
  lake TSK started from woof's initial lake skin temperature). Lake mean TSK
  in C at +0/+24/+48 h: Erie 10.09/8.03/6.85 native against 10.09/7.99/6.76
  woof, Ontario 10.38/8.28/7.49 against 10.38/8.28/7.48 (GLSEA Erie
  10.22/9.37/8.71, Ontario 10.60/10.14/9.57). Against MRMS the native run
  scores like woof's `--lakes clm` run: Erie lee mean 31.7 against 31.9 mm,
  Ontario 35.0 against 35.6 mm (MRMS 27.9 and 31.0), max 127/152 against
  127/148 mm, Ontario max offset 12.2 km both, band latitude MAE/bias Erie
  11.7/-8.7 against 11.5/-8.6 km, Ontario 8.2/-2.8 against 8.4/-2.9 km, 50 mm
  FSS .69/.81/.87 against .70/.82/.87 at 9/27/51 km, domain mean 4.28 against
  4.25 mm (MRMS 4.53). Spatial correlation of the 48 h totals is .997-.999.
  `module_sf_lake.F` and the lake call in `module_surface_driver.F` are
  identical in WRF 4.7.1 and 4.8.1, so the result holds for both. The native
  run uses RRTMG where woof uses RTE+RRTMGP, and a fixed 18 s step.
- **Lake-effect cores are over-intense.** The 50 mm FSS falls from
  .81/.89/.94 to .70/.82/.88 at 9/27/51 km, and the Erie lee band sits
  8.6 km south of MRMS (7.5 km with the defaults). The 10 mm FSS improves
  (.76/.83/.88 to .79/.86/.90).
- **`lake_depth` is a download.** `woof go` fetches the WPS `lake_depth`
  geography itself when the lake model needs it and the tree lacks it (about
  2.4 MB to download, about 1.9 GB unpacked). Stage it ahead with
  `woof fetch-geog --datasets lake_depth --source ncar` (`--root DIR` for a
  non-default tree), or set `use_lakedepth = 0` to run on the uniform
  `lakedepth_default` and need none.
- **Hex R2 starts too cold unless asked.** On the hex MPAS-suite route
  (`config_clm_lake_backend`), lakes start from the forcing's skin
  temperature (lakeini), about 1.4 K colder than GLSEA on the Great Lakes
  case, unless you name `--physics lake_state_source=...` (below).

## `woof go --lakes`

| switch | `sf_lake_physics` | `use_lakedepth` | `lake_state_source` |
|---|---|---|---|
| `--lakes clm` (recommended where lakes matter) | 1 | (unchanged, default 1) | `auto+era5` |
| `--lakes ic` | 0 | (unchanged) | `auto+era5` |
| `--lakes off` | 0 | (unchanged) | `auto` |

- `clm` turns on WRF's CLM lake model. It uses WPS bathymetry (the
  `lake_depth` geography) and starts the lakes from GLSEA where GLSEA covers
  and from ERA5's FLake state elsewhere. `woof go` downloads `lake_depth`
  itself when the tree lacks it, before the forcing download (about 2.4 MB to
  download, about 1.9 GB unpacked; NCAR is its only source). A failed download
  refuses and names `woof fetch-geog --datasets lake_depth --source ncar`
  (add `--root DIR` for a non-default geography tree). Every other missing
  geography dataset still refuses with `woof fetch-geog --config <stem>.lakes-clm-<hash>.toml`.
  `use_lakedepth = 0` (uniform `lakedepth_default`) needs no bathymetry, and go
  does not fetch it. `clm` also needs an active
  land-surface scheme (`sf_surface_physics` 1, 2, 3, 4 or 8) and is refused
  up front otherwise.
- `ic` keeps WRF's water-point lakes but replaces the forcing's lake skin
  temperature with the same initial state.
- `off` writes the defaults.

Every domain gets the same setting. The switch removes the per-domain `sf_lake_physics` and
`lake_state_*` keys (and `lake_state_path`/`lake_state_accept_licence`);
`use_lakedepth`, `lakedepth_default` and `lake_min_elev` stay as you set them,
per domain or in `[shared]`. `--lakes` is refused with `--branch-from` and on
stage-only launches. Like `--wind-farms`, it
writes an immutable copy of the configuration beside the original, named
`<stem>.lakes-<mode>-<hash>.toml`, and launches that copy. The switch only
configures the WRF route (`[model] engine = "wrf"`). On a hex configuration it
refuses `clm` and `ic`, and `woof go` on hex refuses `--lakes` by name.

The sources, their licences, the ARCO publication lag and the Alpine lake
evidence are in [lake-state-initialization.md](lake-state-initialization.md).

## Hex

On the WOOF column route (R1), `woof hex forecast --physics sf_lake_physics=1`
runs the same CLM lake kernel. It reads the lake mask and depth from
`--surface-statics` (`woof hex surface-statics`). Every lake call has been
replayed bitwise against WRF's kernel on CUDA and Metal.

On the MPAS-suite route (R2), `--physics config_clm_lake_backend=hex-cuda`
runs the same kernel on the LAKEMASK cells of `--surface-statics`. It starts
every lake from the forcing's skin temperature (lakeini) unless you also name
`--physics lake_state_source=auto|auto+era5|era5|<row>` (with
`lake_state_path` / `lake_state_accept_licence` for a restricted row). Then
the lake water temperature, ice and profile come from the same
`initialize_surface` the WRF route and hex R1 run, and lakeini starts from
that bound state (bitwise WRF lakeini from the same state, CUDA and Metal).
Without the key the run is word for word what it was, on the Great Lakes case
about 1.4 K colder than GLSEA. Unlike R1, `auto` is not the default here: a
source is bound only when named. The key is refused by name without the lake
service (`forcing` is the skin start and is accepted as a no-op). R2 lake runs
refuse restarts, so a resume never re-fetches the state
([mpas-physics-seam.md](../components/hex/docs/manual/mpas-physics-seam.md)).

Cost on R2, measured with 400k cells of which 15,925 are lake columns: about
50 ms per lake call on Metal (M-series, strict and fast) and 6.5 ms on CUDA
(RTX A6000). On Metal, 46 ms of that is the lake kernel. Metal keeps each
column's WRF work arrays in thread-private memory: about 10 KB per thread,
with no device arena like CUDA's. Strict numerics (soft binary64) and fast
(df64) take the same time, so the double-precision emulation is not what
limits the kernel. Threadgroups of 64 to 256 threads instead of 32 gave the
same words and no gain. Scattering the work copy into `lake_columns` costs
0.8 ms, and deferring it saved nothing measurable.

## Lake extent

`--lakes` does not change which cells are lakes. Where the WPS 30-arc-second
lake mask is wrong (in the Alps it marks glacier and rock as lakes),
`[static.highres] fields = "lakes"` takes the lake extent from the
CGLC-MODIS-LCZ 100 m land cover (opt-in,
[high-resolution-static-geography.md](high-resolution-static-geography.md)).
