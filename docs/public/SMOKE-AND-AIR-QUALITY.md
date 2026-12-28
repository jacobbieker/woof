# Smoke, dust and air quality

WOOF-ArWen can carry wildfire smoke, dust, sea salt, black and organic carbon and
the CAMS air-quality gases through a forecast, at the forecast's own
resolution. Everything here is off by default: a configuration without
`chem_sets` runs exactly as it always has, and its wrfout files are byte for
byte the same.

There is no gas-phase chemistry. Ozone, NO2, CO and SO2 are carried,
mixed, deposited and taken in at the edges; nothing produces or destroys
them. That is a deliberate scope, not a gap waiting to be filled.

## Turning it on

Each option is a set of species, named in `[shared]`, plus the sources
that feed them.

### Wildfire smoke (HRRR-Smoke style)

HRRR-Smoke is off by default (opt in with --smoke). With 2.9.4 a full-CONUS step on 8 RTX 5090 cards took 3.50 s with it against 0.295 s without; it has not been timed since. History is written at the domain's history interval, hourly unless `--history-interval` sets another. The packaged `hrrr_v4_gsd41` recipe ships smoke off; `--smoke` on `woof go`, `woof domain --recipe`, `woof standby` and `woof race` turns on its full HRRR-Smoke set (measured on full CONUS, 8x RTX 5090). A card that cannot hold the smoke still drops it for that run and says so.

```toml
[shared]
chem_sets = "smoke"
# chem_sources = "gbbepx"     # the default fire source
# chem_sources = "gfas"       # recommended where you have an ADS key
# chem_sources = "rave-3km"   # North America, hourly
```

Fire emissions: `gbbepx` (default) | `gfas` (recommended; needs ADS key) |
`rave-3km`.

One transported smoke tracer (fire PM2.5). The fire source is one of:

| `chem_sources` | product | coverage, timing | injection height |
|---|---|---|---|
| `gbbepx` (default) | NOAA GBBEPx v5 blended MODIS/VIIRS biomass-burning emissions, public, no account | global, daily means at 0.1 deg, a day's file read 28 h after the day starts | none in the product: the Freitas plume model on its daily mean fire radiative power (`MeanFRP`) |
| `gfas` (recommended; needs ADS key) | CAMS GFAS (ECMWF, MODIS/VIIRS FRP assimilated), Copernicus Atmosphere Data Store, CC-BY-4.0, free account | global, daily at 0.1 deg since 2003, a day read 48 h after it starts | yes: GFAS's own plume bottom and top altitudes; no Freitas solve |
| `rave-3km` | NOAA RAVE v2 (ABI + VIIRS), public, no account | North America, hourly at 3 km | none in the product: the Freitas plume on its hourly fire radiative power |

Name one fire source; with none named the smoke set takes `gbbepx`, and
two are refused (one row has one plume and one diurnal carry, and two
products would count the same fires twice). Emissions are placed on the
grid with a mass-exact cell-sum remap (GBBEPx's flux density is first made
kg per 0.1 deg cell per hour with the cell's spherical area); the Freitas
plume model lifts them (recomputed every hour), a diurnal cycle spreads
them over the day, vertical mixing carries them through the boundary
layer, and large-scale rain washes them out (`wetscav_onoff = -1`, the
default with `smoke`; set 0 to turn it off).

GFAS (opt-in, recommended). GFAS carries injection heights from its own
plume-rise model, so the smoke is placed between GFAS's plume bottom and
top altitudes (m above sea level) rather than by a plume model run on a
daily mean fire power: the mass is spread over the model layers between
them by thickness, the part of the plume below the first model interface
is emitted at the surface, and a plume whose top lies in the lowest layer
is a surface emission (`woof.core.chem_plumerise.height_bounds`). Heights
are remapped as each model cell's PM2.5-mass-weighted mean of the GFAS
cells it receives smoke from. GFAS is daily, so the newest posted day's
heights hold for the whole run while the diurnal cycle scales the mass
(as `gbbepx`). It needs a free Copernicus ADS account: put the personal
access token in `$ADS_API_KEY` or `~/.adsapirc` (two lines, `url:
https://ads.atmosphere.copernicus.eu/api` and `key: <token>`), and accept
the GFAS licence once on its dataset page. Without a key the first GFAS
fetch (the run's data fetch, before the forecast starts) is refused with
these steps and the advice to run `gbbepx`. Each day is one
request of about 80 MB (four global fields), cached under the user cache
dir. Not yet checked against a downloaded file: the NetCDF variable names
and units the ADS returns, and the 48 h availability (both declared in
`woof/data/chem/sources/gfas.json`; a mismatch is refused, not guessed).

GBBEPx plume rise. GBBEPx has no injection height, so its smoke rises
with the same Freitas plume-rise model HRRR-Smoke and RRFS-SD run (a port
of GSL's `module_smoke_plumerise`, `woof/core/chem_plumerise.py`), driven
by each 0.1 deg cell's daily mean fire radiative power. That is coarser
than the hourly 3 km fire power the model is tuned for: several fires in
one 0.1 deg cell are one averaged fire to it, and the diurnal peak of fire
power is replaced by the prescribed cycle. On a model grid finer than
0.1 deg each cell's smoke mass is shared among the model columns it
covers, while every one of those columns runs the plume of the whole
cell's fire power (`"aggregation": "touch"`): the plume is the source
cell's, as if computed at 0.1 deg, and the mass is conserved. Expect the injection heights of
large, intense fires to be less sharp than with RAVE; over North America
prefer `rave-3km`. GBBEPx's diurnal cycle peaks at 14:50 local solar time
everywhere (the GSL North American peak hours continued around the globe);
RAVE keeps GSL's North American peak bands.

Fire timing, `fire_emission_mode`:

| value | what it uses | when |
|---|---|---|
| `"trailing_24h_dcycle"` | what each fire gave off in the 24 hours before the start (the newest posted hour included, so a fire a few hours old already emits; for daily GBBEPx, the newest posted day), spread over the day on a diurnal cycle peaking in the late afternoon | the default; HRRR-Smoke's method, what a real-time forecast has |
| `"observed_hourly"` | the hour itself | hindcasts only; refused past the newest posted file |
| `"daily_mean_dcycle"` | NOAA RRFS's daily mean scaled by fire-weather potential | needs the previous day's model fire-weather fields, so it is refused at a cold start |

The previous default, the same hour of the previous day
(`"persistence_hourly"`), is refused: a fire younger than a day emitted
nothing under it.

#### Fire diurnal cycle from geostationary fire power (opt-in)

```toml
# fire_diurnal_profile = "solar"    # the default: the fixed local-solar curve
# fire_diurnal_profile = "geo_frp"  # each fire's own hourly shape, seen from geostationary orbit
# fire_diurnal_profile = "geo_frp_seen"  # the same, without reading cloud as "no fire"
```

Under `"geo_frp"` an hour with scans but no fire pixel is zero fire, also
when cloud hid the fire. `"geo_frp_seen"` reads each ABI scan's Mask and
separates "seen, no fire" (stays zero) from "not seen": cloud, glint or solar
block, missing input, no background or a retrieval error. An hour without a
detection in which less than half of the cell's processable pixels were seen
(or which had no scan) takes the solar curve's value times the ratio of
observed fire power to the solar curve over the other hours. With fewer than
6 seen hours of 24 the fire keeps the solar curve (`FIRE_DCYCLE` 8). The run
prints the share of hours filled and of pixels not seen. MTG, Himawari and
GK-2A list products carry no quality mask, so their scanned hours count as
seen and the printed count says how many cells that is. The first use
downloads each hour's full-disk files again if only the fire pixels were
cached.

Under `"geo_frp"` the trailing-24 h timing keeps each fire's daily total
(GBBEPx's daily mean, or an hourly source's trailing mean) but spreads it
over the day by the fire radiative power geostationary imagers saw over the
same 24 hours, instead of the fixed curve peaking at 14:50 local solar time.
The same hourly shape scales the fire power the plume rise sees, so a fire
seen peaking at 21 UTC lofts its smoke at 21 UTC. The 24 hourly emissions
sum to the daily total (to float32 rounding). `woof/chem_geo_frp.py`; the
sources and thresholds are in `woof/data/chem/fire/geo_frp_sources.json`.

- Fires are grouped on a 0.25 deg grid (one shape per cell; a cell short of
  detections borrows its 3 x 3 neighbourhood, across the date line too).
- Hourly fire power of a satellite: each scan's summed pixel power in the
  cell, averaged over the scans present in the hour, so a missing 10-minute
  scan does not read as a quieter fire.
- Where two disks overlap, the satellite with the smaller view zenith that
  meets the thresholds is used; satellites are never added together, so no
  fire power is counted twice.
- The geostationary shape replaces the solar curve only with at least 6
  fire-pixel detections in at least 3 distinct hours, a view zenith of at
  most 65 deg (`woof.obs.imager_scene.LIMB_ZENITH_DEG`), and at most 3 hours
  without any scan (filled by interpolation). Otherwise the fire keeps the
  solar curve.
- Every fire cell records which it used in `FIRE_DCYCLE`: 1 the solar curve
  (`"solar"`), 3 no geostationary coverage, 4 seen only beyond 65 deg, 5 too
  many hours without a scan, 6 too few detections, 7 the covering source is
  refused, 10 GOES-East, 11 GOES-West, 12 MTG, 13 Himawari, 14 GK-2A. The
  run also prints the count of fire cells per profile.

| source | product | access |
|---|---|---|
| GOES-East (GOES-16, GOES-19 from 2025-04-07) | ABI L2 FDC full disk, 10 min | NOAA's public AWS bucket, no account (the Source Cooperative `bkr/geo` mirror holds no FDC store) |
| GOES-West (GOES-17, GOES-18 from 2023-01-04) | as above | as above |
| MTG FCI (0 deg) | LSA SAF FRP-PIXEL list product | EUMETSAT/LSA SAF account: put the files in `<cache>/geo-frp/mtg-fci/` |
| Himawari AHI (140.7 E) | JAXA L2 Wild Fire (WLF) CSV | JAXA P-Tree registration: `<cache>/geo-frp/himawari/` |
| GK-2A AMI (128.2 E) | NMSC L2 fire detection | KMA/NMSC registration: `<cache>/geo-frp/gk2a/` |

`<cache>` is the fire-source cache, `$WOOF_CHEM_SOURCE_CACHE` or
`~/.woof/chem-sources`. GOES hours are reduced to their fire pixels once and
kept there as small `.npz` files; an hour is read only once a real-time run
would have had it. An account source with no files for the window is
refused by name on screen, and the fires only it covers keep the solar curve
(code 7). The MTG, Himawari and GK-2A readers follow the products'
documented names (`LATITUDE`/`LONGITUDE`/`FRP`; the CSV's `Lat`/`Lon`/`FRP`
columns) but have not been checked against real files, which need the
accounts; a file without those names is refused, naming what it lacks.

Caveats: a fire hidden by cloud for part of the day loses those hours
(the shape is what the satellite saw, and an hour with scans but no
detection emits nothing), which is why a few detections are not enough;
the shape is the window's, persisted into the forecast like the daily total.

Smoke already in the air: a run that starts from HRRR (`[fetch] source =
"hrrr"` or `"hrrr-prs"`) takes HRRR-Smoke's own 3-D smoke as its start
state and as its edge values every hour (the `hrrr-native-smoke` source,
added to `chem_sources` for you), so it begins with the smoke HRRR has in
the air and smoke from fires outside the domain blows in. `woof go`
fetches it with the forecast's other data; by hand:

```
python -m woof.data_store_fetch fetch --source hrrr-native-smoke --area S,W,N,E --start START --end END
```

A run that starts from anything else starts with no smoke and takes none in
at the edges, so it spins its smoke up from the fires inside the domain.

### Dust, sea salt and carbon (GOCART-lite)

```toml
[shared]
chem_sets = "gocart_primary"
dust_opt = 1
seas_opt = 1
```

`gocart_primary` carries five dust bins, four sea-salt bins and the
hydrophobic and hydrophilic black and organic carbon, with WRF-Chem's
GOCART dust (`dust_opt = 1`), AFWA dust (`dust_opt = 3`) or University of
Cologne dust (`dust_opt = 4`, Shao's size-resolved saltation and bombardment
scheme with `dust_schme` 1-3), GOCART sea salt,
gravitational settling, dry deposition and carbon aging, and computes the
550 nm extinction and aerosol optical depth. `dust` carries the dust bins
alone. The dust source needs three static datasets the default geography
download leaves out:

```
woof fetch-geog --datasets chem-dust
```

`gocart_lite` and `gocart_simple` add the sulfur rows (SO2 to sulfate,
WRF-Chem's simple GOCART chemistry). They need background OH, H2O2 and NO3
from the CAMS forecast (`chem_sources = "cams-oxidants"`, which needs the
Atmosphere Data Store key below); without them the configuration is
refused. On the regional route, `chem_sources = "wrf-gocart-bg"` reads
WRF-Chem's own file instead (prep_chem_sources' `-gocartBG.bin` or
`wrfchemi_gocart_bg_d01`, which you supply in
`<chem source cache>/wrf-gocart-bg/`); see FORK.md.

### Anthropogenic PM (urban PM2.5)

```toml
[shared]
chem_sets = "gocart_primary,anthro_pm"
# chem_sources = "edgar-v81"   # the default for anthro_pm; name another
#                              # inventory here to use it instead
# chem_sources = "cams-reg-ant" # Europe only; files you download (below)
```

`anthro_pm` carries GOCART's unspeciated PM rows, `P25` (fine) and `P10`
(coarse), and with an inventory in `chem_sources` the GOCART rows take
anthropogenic emissions through WRF-Chem's `emiss_opt = 6` arithmetic:
`BC1` and `OC1` the inventory's black and organic carbon, `so2` its SO2
(in the sulfur sets), `P25` the PM2.5 left after its BC and organic matter
(PM2.5 - BC - 1.8 OC, the 1.8 being GOCART's own organic-matter factor) and
`P10` the coarse PM (PM10 - PM2.5), both clamped at zero
(`woof/data/chem/speciation/gocart.v1.json`). The emitted `PM2_5_DRY` and
`PM10` then equal the inventory's PM2.5 and PM10. Inventories:
`edgar-v81` (EDGAR v8.1 air pollutants, 2022 annual totals at 0.1 deg,
CC-BY-4.0, downloaded once and checksum-pinned) or the download-free
`synthetic-anthro` (analytic plumes for tests; not an inventory). Enable
one: two for the same rows are refused. EDGAR is the default: an
`anthro_pm` run whose `chem_sources` names no inventory gets `edgar-v81`
added (the resolved list is what the run's receipt records); naming any
inventory, `synthetic-anthro` included, keeps the default out.
`gocart_primary` alone takes no anthropogenic BC/OC unless an inventory is
named. The inventory is remapped to the model's mass points bilinearly;
where a model cell is larger than half an inventory cell the frame is the
mean over the cell's footprint (an n x n lattice of bilinear samples), so
a city between coarse model points keeps its mass. Emissions are released
into the lowest model level, and follow the sector temporal profiles below.

#### CAMS-REG-ANT, the European inventory (opt-in)

`chem_sources = "cams-reg-ant"` replaces EDGAR with CAMS-REG-ANT, the
Copernicus regional anthropogenic inventory (TNO), yearly totals on
0.05 x 0.1 deg cells. It feeds the same rows as EDGAR: `P25`, `P10` and
`so2` in the GOCART sets, and every RADM2 `e_*` row through the RADM2
speciation.

- **Coverage.** Europe, 30-72 N and 30 W-60 E. A domain with any mass
  point outside that box is refused by name. WOOF does not splice
  CAMS-REG with EDGAR at the edge, so run `edgar-v81` for such a domain.
- **No BC or OC.** CAMS-REG's gridded files lump PM into PM2.5 and PM10;
  TNO's EC/OC split is a profile table, not a field. So `BC1`/`OC1` take
  no anthropogenic emission from it, and its whole PM2.5 goes to `P25`
  (RADM2: `e_pm25i`/`e_pm25j`). The emitted `PM2_5_DRY` still equals the
  inventory's PM2.5.
- **NOx.** ECCAD converted CAMS-REG's NOx to NO mass. WOOF's speciations
  read NOx as NO2-equivalent mass, as EDGAR gives it, so the field is
  scaled by 46.0055/30.0061. A file whose variable carries
  `molecular_weight = 46` is not scaled.
- **Files.** ECCAD (https://eccad.sedoo.fr, dataset CAMS-REG-ANT) needs a
  free account and has no download API, so WOOF never downloads CAMS-REG.
  Download the yearly NetCDF files (kg m-2 s-1) for CO, NH3, NMVOC, NOx,
  PM10, PM2.5 and SO2. Put them where the other emission inputs are
  prepared: the emission cache, `$WOOF_CHEM_SOURCE_CACHE` or
  `~/.woof/chem-sources`, under `cams-reg-ant/`.
  - **Matching.** A file is matched to its species by a token in its name
    (`co`, `nh3`, `nmvoc`, `nox`, `pm10`, `pm2_5`, `so2`), and to its year
    by a 4-digit year in its name.
  - **Year.** The run uses the newest year every species has.
  - **Variable and grid.** The variable read is ECCAD's sector total
    `sum`; the grid is the file's own.
  - **Refusals.** A missing species, two files of one species and year,
    another unit, fill values, a monthly file (by its name, its time
    bounds or its shape) and an axis that is not a regular (lat, lon) grid
    are each refused by name.
  - **When the check runs.** A missing file is refused when the run
    starts, before the first step.
- **Receipt.** The forecast receipt records each file's name, sha256,
  size and year, and the NOx basis.
- **Time.** The yearly mean follows the same sector temporal profiles as
  EDGAR. Their sector shares are EDGAR's, not CAMS-REG's.
- **Unverified.** No real ECCAD file has been read yet (the WOOF hosts have
  no ECCAD account). The file-name tokens, the `sum` variable and the grid
  spacing follow ECCAD's documentation and are checked when the file is
  read.

#### Inventory temporal profiles

```toml
[shared]
# inventory_temporal_profiles = "edgar"        # the default
# inventory_temporal_profiles = "edgar_solar"  # local mean solar time
# inventory_temporal_profiles = "none"         # constant annual mean
```

EDGAR v8.1 is an annual 2022 mean. By default each inventory field is
scaled by a factor for the month, the day of the week and the hour of the
local day, for the GOCART rows (`emiss_opt = 6`) and RADM2/RADM2SORG
(`emiss_opt = 3`) alike. The factor's mean over a local calendar year is 1,
leap years included, so the inventory's annual total is kept (the weekday
factor is renormalised over each calendar month's own days, and every
profile is renormalised when the table is loaded).

- **Data.** The table `woof/data/chem/temporal/edgar-temporal.v1.json` is
  generated by `tools/chem_temporal/make_edgar_temporal_profiles.py` from
  published files only, pinned by sha256: the EDGAR temporal profiles
  (Crippa et al. 2020, *Sci. Data* 7, 121, doi:10.1038/s41597-020-0462-2;
  monthly per country or region, weekly and hourly per country, local
  time) and the EDGAR v8.1 national totals by IPCC category for 2022, both
  CC-BY-4.0 (c) European Union, JRC. Nothing is downloaded at run time.
- **Sectors.** EDGAR's TOTALS grids carry no sector, so each field's
  factor is a mix of ten sector groups (power, industry, road transport,
  other transport, residential and commercial, solvents, manure,
  agricultural soils, agricultural waste burning, waste) weighted by that
  field's sector shares in the point's latitude band (2022 national totals
  summed over the band). Each group's profile is the emission-weighted mean
  of the band's countries' EDGAR profiles. Bands: north of 23.44 N, the
  tropics, south of 23.44 S, so residential heating peaks in each
  hemisphere's own winter.
- **Local time.** `"edgar"` takes UTC plus the nominal time zone,
  round(lon/15) whole hours, and rebuilds the frames once per UTC hour.
  `"edgar_solar"` takes local mean solar time, UTC + lon/15 h, evaluated at
  the start of each UTC minute.
- **What it misses.** Countries' civil time zones and daylight saving
  time; per-country profiles (one band-mean profile per sector); the model
  cell's own sector mix (a cell dominated by a power plant or a motorway
  gets its band's mix); international shipping and aviation, which are
  left out of the shares, so a ship lane follows the land mix of its band;
  year-specific events. The factor jumps at the band edges.
- **Scope.** It applies to annual inventories this provider serves
  (`edgar-v81`). The `synthetic-anthro` stand-in stays constant, and fire
  emissions keep their own diurnal cycle. The receipt's `time_profile`
  names the table, its sha256, the local-time rule and the hour evaluated;
  it reads `annual_mean_constant` when the profiles are off. A chem
  checkpoint written before this option (constant frames) reads as the
  default on resume and takes the profiles from the resume on; resume it
  with `"none"` to keep it constant. A checkpoint written with `"none"` or
  `"edgar_solar"` binds that choice.
`P25` takes WRF's background value (1 ug/kg) at inflow edges; no
start-state source fills it, so it spins up from the emissions. Add
`smoke` for fire PM2.5 and `dust_opt`/`seas_opt` for dust and sea salt.

### City and industry emissions (EDGAR)

```toml
[shared]
chem_sets = "gocart_primary"
chem_sources = "edgar-v81"
```

`edgar-v81` adds the European Commission's EDGAR v8.1 inventory for 2022
(CC BY 4.0) to the lowest level: black and organic carbon, and SO2 where the
sulfur rows are on. `woof go` downloads the three files (48 MB, no key)
once and keeps them. Each model cell takes the inventory's mean over the
cell, so the emitted mass is the inventory's at any grid spacing. Combine it
with other sources by name: `chem_sources = "rave-3km,edgar-v81"`.

### Lifting by storms

With a cumulus scheme on (`cu_physics`, grids coarser than about 4 km) its
storms carry every species: updrafts take smoke, dust and gases out of the
lowest kilometres and leave them aloft, and the rain washes out the part
that dissolves. This is WRF-Chem's convective transport
(`chem_conv_tr = 1`, WRF's default), driven by the half-hour mean of the
scheme's own rain. It covers deep storms; shallow, rainless cumulus moves
nothing. Any scheme's rain drives it, where WRF-Chem leaves Grell-Freitas
to that scheme's own tracer code. `chem_conv_tr = 0` turns it off, and
`conv_tr_wetscav = 0` keeps the lifting without the washout. Where the grid
resolves its storms, no cumulus scheme runs and the winds do the lifting.

### Air quality from the CAMS global forecast

```toml
[shared]
chem_sets = "cams_aq"
chem_sources = "cams-global"
```

Ozone, NO2, CO and SO2 from the Copernicus Atmosphere Monitoring Service
forecast, interpolated to the domain at its start and fed in at its edges as
the forecast runs, then carried with WRF-Chem's Wesely dry deposition. With
`cams-global` enabled, the GOCART dust, sea-salt, carbon and sulfate rows
take their start and edge values from CAMS as well.

CAMS data comes from the Atmosphere Data Store and needs your own
personal access token in `~/.adsapirc`:

```
url: https://ads.atmosphere.copernicus.eu/api
key: <your token>
```

and, once, the store's terms of use, data protection statement and the
CAMS product licence accepted on its website with the same account. Until
then every request is refused and `woof go` stops at its chem fetch stage
naming the remedy.

### Sets together

Sets combine: `chem_sets = "gocart_primary,smoke"` runs both, and the
PM2.5 and PM10 fields then include the smoke.

### Aerosol-aware microphysics

With the aerosol-aware Thompson scheme (`mp_physics = 28`),

```toml
[shared]
aerosol_mp_coupling = "diagnose"
```

sets Thompson's water-friendly and ice-friendly aerosol numbers from the
dust, sea-salt, sulfate and organic-carbon rows after every chem step (NOAA
GSL's `get_niwfa`), so the clouds form on the forecast's own aerosol. Those
rows must start from real values: enable `cams-global` in `chem_sources` so
CAMS fills them at the start and at the edges. Without a source that fills
them they start at zero, the clouds would form in almost clean air, and the
configuration is refused.

## What it writes

Every species goes to wrfout under its WRF-Chem name (`smoke`, `DUST_1` to
`DUST_5`, `SEAS_1` to `SEAS_4`, `BC1`, `BC2`, `OC1`, `OC2`, `so2`, `sulf`,
`o3`, `no2`, `co`), with:

| field | meaning | units |
|---|---|---|
| `PM2_5_DRY`, `PM10` | particulate matter (WRF-Chem's GOCART sums, plus smoke) | ug m-3 |
| `DUST_SFC` | near-surface dust | ug m-3 |
| `SMOKE_SFC` | near-surface smoke | ug m-3 |
| `SMOKE_COLUMN` | smoke in the whole column | mg m-2 |
| `EXTCOF55`, `AOD5502D` | 550 nm extinction and aerosol optical depth | km-1, 1 |
| `EDUST1` to `EDUST5`, `ESEAS1` to `ESEAS4` | emitted dust and sea salt | kg m-2 |
| `FRP_MEAN`, `PLUME_TOP`, `FIRE_EMITTED` | fire power, plume top, emitted smoke | MW, m, kg |
| `FIRE_DCYCLE` | the diurnal profile each fire used (solar curve or a geostationary source, see above) | code |

In an Icechunk store (ERA5-style names) these five are
`dry_particulate_matter_2.5um_concentration`,
`dry_particulate_matter_10um_concentration`, `near_surface_dust_concentration`,
`near_surface_smoke_concentration` and `total_column_smoke`, in the units
above. CAMS' `particulate_matter_2.5um` names a single-level field in kg m-3,
so it is not used for the 3-D ug m-3 field.

AFWA visibility (`afwa_vis_opt = 1`) with chemistry reads the five dust bins
as WRF-Chem does (`module_diag_afwa.F`): `AFWA_VIS` adds dust extinction to
the hydrometeor term and `AFWA_VIS_DUST` is the dust-only visibility, word
for word with WRF on CUDA and Metal. Smoke and other aerosol do not enter
it, in WRF or here, so a chem run whose sets carry no dust bins is refused
with `afwa_vis_opt = 1`.

The run receipt carries a mass ledger for every species: what was emitted,
moved through the edges, deposited, settled, washed out and left in the
air, closing to float64 rounding.

The Rust renderer draws `smoke_near_surface`, `smoke_column`,
`pm25_near_surface` (coloured by the EPA AQI breakpoints), `aod_550`,
`dust_near_surface` and `ozone_near_surface` from any wrfout that carries
their fields:

```
woof render --products smoke_near_surface,pm25_near_surface,aod_550 OUT/wrfout_d01_*
```

## Scoring PM against monitors

The station scorer in `woof.verify.obs` can compare `PM2_5_DRY` and `PM10`
with ground monitors from any neutral air-quality station table (AirNow
today). Ask for it by naming `pm25_mass_concentration` and/or
`pm10_mass_concentration` in the surface `variables` list (for example
`surface_parameters(variables=[...])`); it is off by default, so the usual
temperature, dewpoint and wind scores are unchanged. The model value is the
lowest level (k = 0) of the wrfout field, sampled at the station by the
registered interpolation, in ug m-3 on both sides. Station admission,
time matching and the paired frozen station set are the same as for the other
surface variables, so the land and terrain-elevation admission applies to
air-quality monitors too (a monitor on a water point or far from model
terrain is dropped, not corrected). Reports outside 0 to 5000 ug m-3 (PM2.5)
or 0 to 10000 ug m-3 (PM10) are screened out and counted, a station needs at
least 3 matched pairs to enter the per-station statistics, and a run whose wrfout lacks the PM field is
refused by name. Each variable reports bias, MAE and RMSE, per station and
per hour of day.

## OpenAQ observations

`woof.verify.obs.openaq` (Python API, opt-in, nothing runs by default) reads
the OpenAQ archive and scores the model's lowest level against it.

- **Data source and licence.** The anonymous OpenAQ S3 archive
  (`openaq-data-archive`, `records/csv.gz/locationid=<id>/year=<yyyy>/month=<mm>/location-<id>-<yyyymmdd>.csv.gz`,
  columns `location_id, sensors_id, location, datetime, lat, lon, parameter,
  units, value`), fetched with plain HTTPS GETs (no new dependency). The day in
  the file name is the location's local date. OpenAQ data is licensed per
  provider, mostly CC BY 4.0: check each provider's licence and attribution
  before you redistribute anything.
- **Discovery.** OpenAQ's v3 locations API answers 401 without a key, so
  woof does not call it. You pass location ids, optionally narrowed by a bbox
  (`select_locations`) over an index CSV (`id,lat,lon`) that you keep in the
  cache directory as `locations.csv`. No index ships with woof.
- **Cache.** `$WOOF_OPENAQ_CACHE`, else `~/.cache/woof/openaq`. Each day file
  is downloaded once; days with no file are remembered for data older than
  three days. A network failure other than 403/404 raises.
- **Cleaning.** The archive has no quality-flag column. Rows with an empty,
  non-finite or negative value, or outside the seam range, are dropped and
  counted in a `ReadReport`. Nothing is clipped.
- **Hourly means.** Readings are averaged per location and parameter after unit
  conversion. Label convention is hour-ending by default (a reading in
  `(H-1h, H]` belongs to `H`, matching model valid time `H`; OpenAQ stamps
  hourly records at the end of the averaging hour, which this module assumes
  rather than verifies per provider); `label="beginning"` floors instead.
- **Units.** Canonical: ug m-3 for `pm25` and `pm10`, ppb for `o3`, `no2`,
  `so2`, ppm for `co` (the seam units). Gases arrive as ppm, ppb or ug m-3;
  ug m-3 converts with `ppb = ug m-3 / M * R T / p * 1e3` (M: O3 47.9982,
  NO2 46.0055, SO2 64.066, CO 28.010 g mol-1) at the T and p from an optional
  `ambient(location_id, hour)` callback (for example the model's own), else
  25 C and 1013.25 hPa. Any other unit is refused by name. The wrfout gases
  (`o3`, `no2`, `so2`, `co`, ppmv) read at k = 0 through
  `read_model_lowest_level` and scale to the canonical unit; they are not
  added to the surface `variables` list of the frozen-station scorer.
- **Matching.** `match_to_model` pairs each hourly mean with the model at the
  station, nearest cell or bilinear (`sample_field`, as the station scorer).
  You supply the lat/lon to grid index function; points off the grid are
  skipped. There is no land or terrain admission here.
- **Scores** (`score_pairs`, per parameter): bias (model minus observation),
  MAE, RMSE, Pearson correlation, and an exceedance table on 24 h means (UTC
  days, at least 18 paired hours). Hit rate is P(model exceeds | obs exceeds),
  with the false-alarm ratio and the counts. Default thresholds are the WHO
  2021 24 h guidelines, 15 ug m-3 for PM2.5 and 45 for PM10; pass
  `thresholds={...}` (canonical units) to change them, and gases have no
  default.
- **Limitations.** Low-cost sensors and regulatory monitors are mixed unless
  you choose the ids; OpenAQ units and averaging periods vary by provider; the
  ug m-3 to ppb conversion is only as good as the assumed T and p; a model
  cell is not a point monitor, so urban sites read higher than the cell.
  Coverage depends on what each provider has pushed to the archive.

## PurpleAir observations

`woof.verify.obs.purpleair` (Python API, opt-in) reads PurpleAir sensor
history for PM2.5 and feeds the same `match_to_model` / `score_pairs` as the
OpenAQ reader, in the seam variable `pm25_mass_concentration` (ug m-3).

- **Access and key.** The PurpleAir API (`api.purpleair.com/v1`) needs a read
  key (develop.purpleair.com); there is no anonymous route. woof reads it only
  from `$PURPLEAIR_API_KEY` or the first line of `~/.config/woof/purpleair.key`
  (`$XDG_CONFIG_HOME` honoured, `$WOOF_PURPLEAIR_KEY_FILE` overrides), never
  from the repository, and refuses naming both places when none is set. Network
  calls also need `WOOF_PURPLEAIR_NETWORK=1`; tests inject a fetcher and never
  touch the network.
- **Cost and terms.** Billing is in points (a new key starts with one million;
  about 3 points per hourly row for the three fields woof requests, so roughly
  26k points per sensor-year; history is one sensor per request, about two
  weeks per request at 60 min). PurpleAir requires attribution, does not allow
  redistributing raw data, and public or commercial use of results can need
  its permission (the full Terms of Service control; checked 2026-12-03). Raw
  responses are cached under `$WOOF_PURPLEAIR_CACHE`, else
  `~/.cache/woof/purpleair`, outside the repository, and no PurpleAir data or
  sensor id is committed.
- **Sensors.** Pass indexes, or `select_sensors(bbox=(south, west, north, east))`
  for one `/v1/sensors` query (outdoor sensors that reported within `max_age_s`, default a week; pass 0 for a past window).
- **Screens and hourly means.** Rows give PM2.5 cf_1 for channels A and B,
  humidity and temperature. A and B are averaged per hour (label as the OpenAQ
  reader: hour-ending by default), then the hour is dropped when A and B
  differ by more than 5 ug m-3 and by more than 61 % (Barkjohn et al. 2021,
  applied to hourly rather than 24 h means). Negative, missing and
  out-of-range values are dropped and counted in a `ReadReport`. The row time
  is assumed to be the start of the averaging period (`stamp="start"`, not
  verified against live data; 10 minute rows make it immaterial).
- **Humidity correction.** `correction="epa_extended"` (default) is the EPA
  AirNow Fire and Smoke Map version of Barkjohn et al. 2022 (Sensors 22, 9669):
  `0.52 PAcf_1 - 0.086 RH + 5.75` up to 343 ug m-3, then
  `0.46 PAcf_1 + 3.93e-4 PAcf_1^2 + 2.97` (coefficients from the EPA slides;
  discontinuous at 343 by design). `"epa2021"` is Barkjohn et al. 2021
  (AMT 14, 4617, Eq. 10): `0.524 PAcf_1 - 0.0862 RH + 5.75`. `"none"` keeps raw
  cf_1. Fitted on US PA-II sensors; negative corrected values clip to 0 and
  are counted.
- **Limitations.** Low-cost sensors in the model cell comparison; the
  correction is US-fitted; the three-piece cf_atm blend is not implemented.

## What it is not

- No gas-phase chemistry, by design (see the top of this page).
- `aer_ra_feedback = 1` in `[shared]` connects active `optics.gocart`
  mass to option 4 RRTMG or RRTMGP radiation, including clear-sky fluxes.
  See [chemistry radiation feedback](../chem-radiation-feedback.md) for
  spectral assumptions, bulk-smoke composition and event qualification.
- On the four WRF package sets (`radm2`, `radm2sorg`, `gocart_simple`, `dust`),
  `chem_conv_tr = 1` (WRF's default) with no cumulus scheme (`cu_physics = 0`)
  is refused by name, as WRF 4.8.1 stops that run (`chem_conv_tr=1 requires
  cu_diag=1`): set `chem_conv_tr = 0`.
- With a cumulus scheme on, `chem_conv_tr = 1` (WRF's default) lifts the
  species with the storms. Under Grell-Devenyi (93) and Grell 3D (5,
  `cu_diag = 1`) on `radm2`, `radm2sorg` (with `conv_tr_aqchem = 0`: the
  updraft aqueous chemistry is not ported), `gocart_simple` and `dust`,
  WRF-Chem's own transport (`grelldrvct`, with its updraft wet scavenging,
  `conv_tr_wetscav`) runs, word for word with WRF 4.8.1. Under every other
  cumulus scheme and on sets with no WRF package the transport of
  `woof/core/chem_convective.py` runs.
- City emissions come from an annual mean: month, weekday and hour come
  only from the temporal profiles above. EDGAR's GOCART fields here are
  SO2, black carbon and organic carbon only.
- Fire emission (`biomass_burn_opt` 1-5) runs only on the `smoke` set.  On
  `gocart_simple`, `radm2` and `radm2sorg`, where WRF's `add_emis_burn`
  would add the fire plume to the package's species, it is refused by name.
  SORGAM sea salt (`seas_opt = 2` on `radm2sorg`, WRF's
  `sorgam_seasalt_emiss`) is not ported and is refused likewise.
- MYNN's own chem mixing (`mynn_chem_vertmx`) is refused; species mix
  through WRF-Chem's `vertmx` with any boundary-layer scheme.
- Tile streaming is refused for chem runs.

Every refusal names what would go wrong, and the configuration is checked
before anything is downloaded.
