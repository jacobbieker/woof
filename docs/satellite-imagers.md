# Geostationary imagers for data assimilation (opt-in)

woof can read geostationary imager brightness temperatures and reflectances
so that later stages can assimilate them into initial conditions. The plan,
with its sources and gates, is section 11 of
[dev/WRFDA-3DVAR-PLAN.md](dev/WRFDA-3DVAR-PLAN.md). This page covers what
exists today: the SatWeave reader and the GOES ABI, Himawari AHI and Meteosat
SEVIRI and MTG FCI readers for the `bkr/geo` Icechunk stores.

## SatWeave

[SatWeave](https://developers.google.com/weathernext/guides/satweave) is
Google DeepMind and Google Research's global mosaic of GOES-East, GOES-West,
Meteosat 0°, Meteosat IODC and Himawari. It has 17 bands on a 0.1° grid:

- 30-minute steps for 2016-2025;
- hourly steps from 2026, available about an hour after the hour.

```
woof obs satweave fetch --time 2026-11-18T12:00Z --bbox -105,25,-80,45
```

`woof fetch satweave` is the same door.

### What `fetch` does

- It reads the bands (default 6200, 6900, 7330 and 11200 nm) for one time,
  or for a span with `--end`, inside the box (`west,south,east,north`; west
  greater than east crosses 180°).
- It caches each subset under `~/.woof/cache/satweave`, or
  `$WOOF_SATWEAVE_CACHE` or `--cache`. Each subset is a `satweave.nc` with a
  `provenance.json` beside it. The provenance records the store, the
  SHA-256 of every chunk read, and the licence and attribution. A cached
  subset whose digest no longer matches is refused, not read.
- It prints one line per time, saying which satellite covered how many
  pixels.

### How the data are read

- **Transport.** Reads are anonymous HTTPS from
  `storage.googleapis.com`, so no Google account or client library is
  needed.
  - Python 3.14 decodes the zstd chunks with its standard library. Older
    Pythons need `numcodecs`.
  - `--root gs://satweave_1` is read through the same public HTTPS
    endpoint.
  - `--root` (or `$WOOF_SATWEAVE_ROOT`) may also name a local directory
    that mirrors the store layout.
- **Cost.** The stores hold one whole-globe chunk per band per step, about
  8 MB each. A small box therefore costs the same download as the whole
  globe. The cache keeps only the box.
- **Times.** Archive times must be on :00 or :30, and 2026-onward times on
  the hour. `--nearest` rounds instead of refusing.
- **NaNs.** These are SatWeave's own: beyond the geostationary disc, for
  bands a sector's satellite does not carry, and for reflectances at night.
  Values outside a band's published `valid_range` are set to NaN and
  counted in the provenance.

### Satellite and view geometry

SatWeave does not publish which satellite saw a pixel, nor the view angles
or the scan time. woof reconstructs them per pixel.

- **The satellite.**
  - Band availability decides first: 6.9 µm is carried by GOES and
    Himawari but not Meteosat.
  - Then the smallest view zenith decides, from each sector's nominal
    sub-satellite longitude.
- **The flags.**
  - Every pixel is marked as reconstructed.
  - Pixels a second satellite sees under 70° are flagged as overlaps,
    because SatWeave blends them.
- **Dates.** The table starts on 2018-11-14, the first date when every
  sector is ABI, AHI or SEVIRI. Earlier scenes are refused for
  reconstruction.
- **GOES-19.** From 2025-04-04 GOES-East is GOES-19. CRTM v2.4.1 has no
  GOES-19 coefficients that it can read, so the scene names GOES-16's
  `abi_g16` as the sensor to simulate it with, and says so.

### Licence

SatWeave is CC BY 4.0. Every scene, cache entry and command run carries the
attribution, and a product built from these data must keep it:

> SatWeave geostationary mosaic by Google DeepMind and Google Research,
> licensed CC BY 4.0. Contains modified EUMETSAT Meteosat data; NOAA GOES-R
> series data via Google Cloud Public Datasets; JMA Himawari-8/9 data via
> NOAA NODD on Google Cloud, modified by Google.

woof commits and ships no SatWeave data. SatWeave is experimental and is
not an official forecast or warning product.

## GOES ABI from the `bkr/geo` Icechunk stores

Source Cooperative's `bkr/geo` holds geostationary imagery as Icechunk
repositories that anyone can read. woof reads GOES ABI from
`bkr/geo/virtualized/`: one repository per satellite and channel
(`goes{16,17,18,19}_radf_C{01..16}`), whose chunks are references into
NOAA's own ABI L1b full-disk files. A read is NOAA's radiance with its
quality flags, calibration and navigation, so the satellite, view angles and
scan time are known rather than reconstructed.

```
woof obs geo fetch --satellite 16 --time 2025-03-01T18:00Z --channels C08,C09,C10,C14 --bbox -105,25,-80,45
woof obs geo list --satellite 19 --channel 8 --coverage
```

`woof fetch geo` is the same door as `woof obs geo fetch`.

- **Values.**
  - Channels 7-16 come out as brightness temperature, converted with the
    file's own Planck constants.
  - Channels 1-6 come out as reflectance factor (%), from `kappa0`.
  - A pixel whose quality flag is not 0 is NaN, and is counted in the
    provenance.
  - The 0.5 and 1 km channels are averaged onto the 2 km grid.
  - `--channels` takes ABI channels (`C08` or `8`) or band wavelengths
    (`6200`).
- **Time.**
  - The scan nearest `--time` is used, within `--tolerance-minutes`
    (default 5). A scan's time is the middle of the scan.
  - Each row's time is placed linearly between the scan's start and end.
  - Each channel's archive is split into dated segments: `_<date>` holds
    scans up to that date, and the undated store holds the newest.
  - woof opens the segment that should hold the case, checks its time
    coordinate, and refuses with each segment's span if none has a scan in
    tolerance.
  - A store being written can have an unreadable newest snapshot. woof
    then reads up to 8 snapshots back, and records which one it used.
- **Cache.**
  - Subsets are cached under `~/.woof/cache/geo`, or `$WOOF_GEO_CACHE` or
    `--cache`, as a `scene.nc` with a `provenance.json`.
  - The provenance records the store, snapshot, scan bounds, rejected
    pixel counts and a SHA-256 of the raw counts read.
  - A changed file is refused by the explicit reader; the fetch path
    treats it as a cache miss and re-reads.
  - The cache is keyed by satellite, UTC time, channels, box, tolerance and
    root, not by the store's contents. A hit is served as is; `--refresh`
    (`refresh=True`) re-reads, and the provenance names the snapshot read.
- **Dependencies.** The reader needs `icechunk` and `zarr`
  (`pip install icechunk zarr`); nothing else in woof imports it.
- **Access.**
  - Reads are anonymous.
  - Only NOAA's public `s3://noaa-*` buckets are allowed as sources of
    referenced chunks.
- **Speed.** A 4-channel box over the central US takes about 40 s cold
  and 2.5 s from the cache.
- **Licence.** NOAA's GOES data are open with no restrictions, and NOAA
  asks for attribution. The command prints it.

Docs for developers: section 11.12 of the plan lists every `bkr/geo` store
and its coverage, including GK-2A, Meteosat and MTG.

## Himawari AHI from the `bkr/geo` Icechunk stores

```
woof obs geo fetch --satellite himawari9 --time 2025-03-01T18:00Z --channels C08,C09,C10,C14 --bbox 120,-10,160,30
woof obs geo list --satellite himawari9 --channel 8 --coverage
```

`--satellite` takes `himawari8` or `himawari9` (`h8`, `h9`), beside the GOES
numbers. The reader is `woof.obs.geo_icechunk.read_himawari_scene`. It reads
`virtualized/himawari{8,9}_isatss_C{01..16}[_<date>]`, with the same dated
segments, snapshot fallback, cache, `--refresh` and anonymous access as the
GOES reader. What differs is what the stores hold:

- **What they are.** NOAA/STAR's "sectorized" full-disk CMI products,
  referenced from `s3://noaa-himawari{8,9}/`. They are not L1b radiances:
  the store has no raw counts, Planck constants or quality flag.
- **Values.**
  - Channels 7-16 are brightness temperature in K, as the store holds it.
    The store quantises it in steps of 0.06 to 0.12 K.
  - Channels 1-6 are reflectance factor, put in %.
  - A pixel is NaN where the store holds its fill value or a non-physical
    value. The provenance counts them as `dqf_rejected`.
  - The 0.5 and 1 km channels (1-4) are averaged onto the 2 km grid.
- **Geometry.** The store names a y-sweep geostationary projection (origin
  140.7 E, height 35785831 m, GRS80). The reader refuses any other
  projection. Pixels are navigated with the GOES-R fixed-grid formulae.
- **Time.** The store gives only the scene start time (minutes since the
  segment's year). The scan end is taken as 10 minutes later, and row time
  is linear over it, north to south. A scene's time is the middle of that.
- **Licence.** JMA's data, distributed by NOAA. The command prints the
  attribution.

On 2025-03-01 at 18 UTC over 120-160 E, 10 S-30 N, the native reader and
SatWeave's Himawari sector agree to -0.06 K in the mean (cell-mean of the
native pixels against SatWeave's 0.1° cell, 6.2 to 11.2 µm), so the
navigation and the calibration match.

## Meteosat SEVIRI from the `bkr/geo` Satpy stores

```
woof obs geo fetch --satellite msg --time 2025-03-01T18:00Z --channels C05,C06,C09 --bbox -10,20,25,50
woof obs geo list --satellite msg --coverage
```

`--satellite` also takes `rss` (the 5-minute rapid scan at 9.5 E) and
`odegree` (the 0° archive, 2018-01 to 2022-04, 27 % of 15-minute scans).
The reader is `woof.obs.geo_icechunk.read_meteosat_scene`. The stores are the
top-level `msg_3000m`, `rss_3000m` and `odegree_3000m`: Satpy-calibrated
SEVIRI Level 1.5 on the 3 km grid, one array per channel, with real data in
the repository (not references to someone else's files).

- **Channels.** SEVIRI's own numbers 1-11 (`C05` is 6.2 µm; this differs
  from ABI's `C08`) or wavelengths (`6200`). Channels 4-11 are brightness
  temperature in K, 1-3 reflectance in %. HRV is not read. The default
  channels are 6200, 7330 and 11200, and SEVIRI has no 6.9 µm.
- **Precision.** The stores keep values as float16. A temperature near
  250 K is quantised at 0.125 K, and near 300 K at 0.25 K.
- **Satellite.** The store names each scan's satellite (Meteosat-8 to 11),
  so the CRTM sensor (`seviri_m08` to `m11`) and the sector (0°, rapid scan
  or IODC, from the projection longitude) come from the data. On
  2025-03-01 the 0° store held Meteosat-10, and the rapid scan held
  Meteosat-11.
- **Time.** The scan is matched by the store's nominal time label, which is
  the end of its 15-minute slot: the scan observed 17:45-17:58 is "18:00".
  The scene's time is the middle of the observation bounds. The archive
  store has only the nominal bounds. Row time runs south to north.
- **Geometry.** The store carries each scan's geostationary coordinates and
  the satellite's actual longitude. woof navigates on MSG's reference
  ellipsoid, and takes view angles from the actual longitude.
- **Cost.** The stores hold one whole-disc chunk per channel and scan, so a
  small box costs a full chunk per channel (about 25 s for three channels).
- **Licence.** EUMETSAT's data policy applies, which depends on how fresh
  and how frequent the data are. `bkr/geo` names no licence of its own. The
  provenance and the command say so, and woof never redistributes the data.

On 2025-03-01 at 18 UTC over 10 W-25 E, 20-50 N, the native reader and
SatWeave's Meteosat sector agree to -0.10, -0.05 and 0.34 K in the mean at
6.2, 7.3 and 11.2 µm (cell means of the native pixels against SatWeave's
0.1° cells).

## MTG FCI from the `bkr/geo` Satpy store

```
woof obs geo fetch --satellite fci --time 2025-03-01T18:00Z --channels C10,C14 --bbox -10,20,25,50
```

The reader is `woof.obs.geo_icechunk.read_fci_scene`, over `mtg_2000m`
(Meteosat-12, 2024-09 on, about 97 % of 10-minute scans). The store holds
the eight infrared and water-vapour channels at 2 km as float16 brightness
temperature. Channels are FCI's numbers in wavelength order (`C10` is
6.3 µm, `C14` is 10.5 µm) or wavelengths (6200, 7330, 10400). FCI has no
11.2 µm band. Time, geometry (WGS84) and caching are as for SEVIRI: the scan
observed 17:50-17:59 is labelled "18:00".

### FCI water vapour radiances (opt-in coefficients)

CRTM v2.4.1's coefficient package has no FCI. CRTM v3's package
`fix_REL-3.2.0.0.tgz` (same SSEC directory, about 3.4 GB) carries
`fci_mtg-i1` for the eight infrared channels (9-16), but only as netCDF,
which woof's CRTM v2.4.1 binary loaders do not read. One opt-in command adds
them to an existing install:

```
python -m woof.rtm.crtm_build --add-fci
```

It streams the v3 package once and keeps the two FCI files
(`SpcCoeff/netCDF/fci_mtg-i1.SpcCoeff.nc`,
`TauCoeff/ODPS/netCDF/fci_mtg-i1.TauCoeff.nc`). It checks each against the
SHA-256 pinned in `woof.rtm.crtm_coeffs`, so a changed package is refused
rather than converted. It then writes them as `fci_mtg-i1.SpcCoeff.bin` and
`.TauCoeff.bin` in v2.4.1's little-endian layout, with a receipt
(`coeffs/fci-coefficients.json`). A later `--install --force` keeps them.
The converter is checked against CRTM's own files: converting v3's
`seviri_m11` netCDF reproduces the 2.4.1 package's `seviri_m11` binaries
byte for byte. CRTM v2.4.1 then loads `fci_mtg-i1` beside `seviri_m11`, and on the
same columns the 6.3, 7.3 and 10.5 µm brightness temperatures sit within
about 1-2 K of SEVIRI's 6.2, 7.3 and 10.8 µm (different spectral responses).

What is known about the coefficients:

- the files were created on 2024-11-27, and `Sensor_Id` was renamed from
  `fci_mtg1` on 2026-02-19. Their history says "Inherited from the REL-3.1.4
  coefficient tree; upstream provenance unrecorded". JCSDA's open issue
  [CRTMv3#398](https://github.com/JCSDA/CRTMv3/issues/398), which adds the
  visible channels 1-8, documents the FCI recipe: crtm-coeffgen with
  LBLRTM 12.17 and the EUMETSAT FCI spectral responses v02 (2021-09-13),
  via the NWP SAF. Visible channels are not in the package yet, and woof
  assimilates infrared only in any case;
- like the 2.4.1 package, the v3 package holds no licence or terms file
  (the CRTM software is CC0). So woof downloads it and never redistributes
  it or anything converted from it;
- generating the coefficients from the published FCI spectral responses is
  possible in principle, but it needs line-by-line (LBLRTM) transmittances
  over a training profile set and JCSDA's coefficient generator. That is a
  large job, and the infrared files already exist. The spectral responses
  are on EUMETSAT's public server and the NWP SAF pages, with no licence
  text found there. pyspectral's Zenodo bundle repackages them under
  CC-BY-4.0;
- MTG-I2 (Meteosat-13) has no coefficients yet. Its scene names
  `fci_mtg-i2`, and the operator refuses it by naming the missing files.

In 3D-Var (`woof.da.var.radiance`), the scene's sensor is `fci_mtg-i1`. Its
`radiance_info` row is woof's own, because WRFDA has none for FCI. Each
channel takes the error of its SEVIRI counterpart. Only the water-vapour
channels 10 (6.3 µm, 2.5 K) and 11 (7.3 µm, 2.25 K) are used. Channel 14
(10.5 µm) is the window channel for the optional window screen. QC is
SEVIRI's: gross checks, no surface or cloud-water tests. VarBC knows FCI by
RTTOV's ids (platform 32, satellite 1, sensor 61), and scan predictors use
the satellite zenith angle as for the other geostationary imagers.
`RadianceQC(use_channels={"fci": ...}, error_k=...)` overrides both
choices. Read the scene with bands that include FCI's (6200, 7330 and
10400 nm; FCI has no 6.9 or 11.2 µm band). Without `--add-fci`, the
operator refuses the sensor by naming `fci_mtg-i1.SpcCoeff.bin` and
`.TauCoeff.bin`, and the platform note gives the command.

## What woof refuses, and why

CRTM v2.4 coefficients decide which imagers can be assimilated. On
2026-11-20 the TauCoeff listing of CRTM's own 2.4.1 package
(`fix_REL-2.4.1_20221109.tgz`, from SSEC) was read, and the plan's measured
inventory of the JCSDA skylab 2.4.1 package (section 11.3) was consulted:

- **GK-2A AMI.** Neither has an `ami_gk2a` file. The CRTM 3 sensor
  list names `ami_gk2`, in a format v2.4 cannot read. So
  `--satellite gk2a` is refused by name for radiance assimilation.
  `woof.obs.geo_icechunk.read_gk2a_scene` reads the AMI level-1B infrared
  channels with KMA's own calibration for WOOF-RDA's water-vapour term (a
  proxy, no CRTM; `woof rda build-geo-wv`). Of the `bkr/geo` AMI stores
  (`virtualized/gk2a_ami_fd_*`), the dated segments hold only about 12 days
  a year; the undated one held 10-minute scans from 2026-01-01 to late
  November 2026 when read on 2026-12-14. Against Satpy's `gk2a_2000m` store
  (2026-10-06) the reader matches pixel for pixel at 6.3 um apart from a
  near-constant -3.2 K offset (Satpy's default spectral-response
  calibration), which the water-vapour term's per-run bias absorbs.
- **GOES-19.** Still on the `abi_g16` stand-in. CRTM maintainers' separate
  `abi_g19` files do not work with v2.4.1. Re-measured today: the 2024
  binary opens but gives `-inf` brightness temperature in every channel
  (channel 8 `nan`), and the 2026 SpcCoeff, in either byte order, fails
  CRTM's byte-order check.

## Clear-sky brightness temperatures from CRTM

`woof.rtm` simulates clear-sky infrared brightness temperatures, and their
Jacobians, with JCSDA CRTM v2.4 or later. CRTM is public domain (CC0). One
command sets it up, and `woof var --radiance-scene` and
`woof.rtm.crtm.ClearSkyOperator` then find it with no environment variables:

```
python -m woof.rtm.crtm_build --install
```

The command:

- clones the pinned CC0 tag `v2.4.1-jedi.2` (the builder refuses a tree that
  is not the CC0 CRTM v2.4+, which includes the CRTM 2.3.0 copy inside WRF,
  as it carries GPL files);
- builds `libwoof_crtm`, using `pixi exec -s netcdf-fortran -s gfortran` when
  the machine has no netCDF-Fortran, and copies the runtime libraries it
  needs beside it, so it keeps loading after pixi's cache is cleared;
- streams CRTM's own coefficient package once (about 4.5 GB read, nothing
  of it stored) and keeps only what woof's imager sensors need: the little-endian
  ODPS `SpcCoeff`/`TauCoeff` files for `abi_g16`, `abi_g17`, `abi_g18`,
  `ahi_himawari8`, `ahi_himawari9`, `seviri_m08` to `seviri_m11`, and the
  emissivity files (about 35 MB in all);
- writes `build-receipt.json` with the CRTM version, the licence hash, the
  library hash and each coefficient file's SHA-256.

Everything lands in `$WOOF_CRTM_HOME`, default `~/.woof/crtm` (`lib/` and
`coeffs/`). `WOOF_CRTM_LIB` and `WOOF_CRTM_COEFFS`, or the `library=` and
`coefficients=` arguments, override it. `--install --force` rebuilds. Without
an install, the operator's errors name the command. The manual route still
works: `crtm_build --source CRTM_SRC --out DIR` with your own checkout.

The wheel does not carry CRTM, because the library needs netCDF-Fortran and
the gfortran runtime on each platform. It does not carry the coefficients
either. The JCSDA repository's `LICENSE` is the CC0 dedication of the
software, and its `README` points at the SSEC FTP/HTTP package for `fix/`.
That package (`fix_REL-2.4.1_20221109.tgz`) holds no licence or terms file.
So woof downloads the coefficients from SSEC and never redistributes them.

- `woof.rtm.profiles.profiles_from_wrf_state` turns woof's prognostic
  columns into CRTM layers: `T`, `P`/`PB`, `QVAPOR`, `PSFC`, `P_TOP`,
  `TSK`, `U10`/`V10`, `LANDMASK`, `XICE`, `SNOWC` and `HGT`. woof carries
  no ozone, so ozone is an approximate US Standard Atmosphere profile
  unless you pass one in.
- `profiles_from_pressure_levels` does the same from an isobaric analysis,
  such as GFS or ERA5.
- `woof.rtm.crtm.ClearSkyOperator(sensors).simulate(...)` returns the
  brightness temperatures. With `jacobian=True` it also returns dBT/dT,
  dBT/dq, dBT/dO3 and dBT/dTskin.
- Each scene's platform names its CRTM sensor: `abi_g16`, `abi_g17`,
  `abi_g18`, `ahi_himawari8`, `ahi_himawari9`, `seviri_m08` to `seviri_m11`.
  GOES-19 uses `abi_g16`, because the `abi_g19` file in 2.4.1 is broken.
- CRTM keeps module state, so only one operator can be open per process.
- Columns viewed at more than 65 degrees sensor zenith are refused.

### Measured first-guess departures

This is one case, run on 2025-03-01 at 18 UTC. The background is the GFS
0.25° analysis, put on 80 terrain-following layers with GFS ozone. The
observations are thinned to about 0.3° and limited to sensor zenith below
65°. Clear sky is decided by two tests: the 11.2 µm brightness temperature
is uniform over the 3x3 neighbourhood, and its O-B is within 3 K. The
second test cuts the tails of the 11.2 µm statistics, which is why the
other bands are the fairer read.

Values are O-B mean / standard deviation in K:

| source and sector | sensor | clear | 6.2 µm | 6.9 µm | 7.3 µm | 11.2 µm |
|---|---|---|---|---|---|---|
| native ABI (`bkr/geo`), GOES-East, 105-80 W 25-45 N | `abi_g16` | 1035 | -0.02 / 0.94 | 0.77 / 0.90 | -0.26 / 0.75 | 0.24 / 1.29 |
| SatWeave, GOES-East, same box | `abi_g16` | 588 | -0.19 / 0.83 | 0.68 / 0.81 | -0.35 / 0.69 | 0.60 / 1.37 |
| SatWeave, GOES-West, 150-125 W 20-45 N | `abi_g18` | 843 | 0.16 / 1.27 | 0.57 / 1.15 | -0.29 / 0.79 | -0.46 / 0.64 |
| SatWeave, Himawari, 120-160 E 10 S-30 N | `ahi_himawari9` | 2970 | 0.03 / 0.91 | 0.89 / 0.84 | -0.13 / 0.70 | -0.23 / 0.78 |
| native AHI (`bkr/geo`), Himawari-9, same box | `ahi_himawari9` | 5365 | 0.02 / 0.98 | 0.84 / 0.88 | -0.15 / 0.72 | -0.16 / 0.74 |
| SatWeave, Meteosat 0°, 10 W-25 E 20-50 N | `seviri_m11` | 2111 | 0.41 / 0.80 | - | 0.09 / 0.97 | 0.25 / 1.40 |
| native SEVIRI (`bkr/geo` `msg_3000m`), same box | `seviri_m10` | 3902 | 0.00 / 0.87 | - | -0.10 / 0.91 | 0.62 / 1.26 |
| SatWeave, Meteosat IODC, 40-70 E 0-30 N | `seviri_m09` | 4023 | 0.39 / 1.05 | - | 0.27 / 0.76 | 0.01 / 1.28 |

Over the same box at the same time, SatWeave minus native ABI averages
0.00 K in every band, with a standard deviation of 0.2 to 0.6 K in the
water-vapour bands. So the two GOES-East rows differ in which pixels pass
the screen, not in calibration.

The 6.9 µm band is 0.6 to 0.9 K warm on both ABI and AHI. That is a
background or operator bias, the kind variational bias correction (VarBC)
removes.

## Into the LETKF (opt-in)

`woof.da.obs_radiance.radiance_to_gridded_obs` turns one scene into LETKF
observation batches, one per band. Its inputs are the scene, the
background ensemble and an open CRTM operator. It works in five steps:

1. **Thinning.** It keeps one pixel per `thin` x `thin` block of model
   columns. That pixel must have every band, a sensor zenith below 65°, no
   limb flag and an attributed satellite.
2. **H(x) per member.** It runs CRTM on every member's column, using the
   pixel's own satellite and geometry.
3. **Clear-sky screening.** A column passes three tests:
   - The 11.2 µm brightness temperature is uniform over the pixel's 3x3
     neighbourhood.
   - Its departure from the ensemble-mean H is within 3 K.
   - If you pass the background condensate, the condensate path above the
     level 100 hPa below the band's peak is small.
4. **Bias correction and gross check.** It subtracts a static per-band
   offset (`bias_k`), then drops departures beyond 3 sigma of the combined
   observation and ensemble spread. Variational bias correction is not
   implemented.
5. **Placement.** Each observation goes at one level per column: the
   model level nearest the peak of the ensemble-mean temperature Jacobian.
   The vertical localisation radius stands in for the width of the
   weighting function. This is the same one-level convention the GOES
   cloud-water-path batch uses.

`wrf_columns(members)` builds the CRTM columns from WRF-named member
states. Any other state works through a function `columns(member, jj, ii)`
that returns `Profiles`. The returned provenance records each band's
counts, its departure statistics and its peak pressures.

### Regional impact case

A test case ran on 2026-10-28 at 12Z over the US Great Plains (28-45N,
105-85W). The ensemble was 31 GEFS members (the 06Z run, 6-hour
forecast), interpolated to a 31-level, 0.5 degree grid. The observations
were SatWeave GOES-East water-vapour bands, with `abi_g16` as the proxy
sensor. Of the 340 model columns, 175 passed the 3x3 uniformity test and
167 also passed the window check, so 167 observations per band went in.
In that run the background-cloud and gross screens rejected no further
columns: the provenance `assimilated` count was 167 per band, equal to the
window-clear count. The independent check uses the 523 pixels that passed
the same uniformity and window tests and were not assimilated. The run used a static
bias per band (the mean O-B: -0.10, +1.20 and -0.31 K), 2 K errors,
400 km / 6 km localisation and RTPS 0.9.

| Band | Assimilated O-B -> O-A RMS (K) | Independent O-B -> O-A RMS (K) |
|---|---|---|
| 6.2 um | 1.04 -> 0.65 | 1.03 -> 0.92 |
| 6.9 um | 1.01 -> 0.62 | 1.00 -> 0.91 |
| 7.3 um | 0.79 -> 0.59 | 0.79 -> 0.72 |

The run was scored against WIS2 radiosondes (`wis2_upper_air`). Rows with
an O-B above 10 K (temperature) or 15 m/s (wind) were excluded from both
the background and the analysis score. There were no aircraft reports at
that hour. The analysis did not degrade the radiosonde score:

| Variable | Background RMS | Analysis RMS |
|---|---|---|
| T 850-500 hPa | 0.40 K | 0.40 K |
| T 400-200 hPa | 2.41 K | 2.40 K |
| u, all levels | 4.12 m/s | 4.11 m/s |
| v, all levels | 3.41 m/s | 3.41 m/s |

The increments are small, with an RMS of 0.02 K for temperature and
0.07 m/s for wind. This is expected for three upper-tropospheric
water-vapour channels with 2 K errors. The case shows that the operator
is wired up correctly; it does not show forecast skill.

## Not yet

These come next, in the plan's order:

- FCI's visible channels and MTG-I2 coefficients (CRTM v3 has neither yet);
- variational bias correction, and the radiance operator for woof's
  3D-Var (plan section 11).
