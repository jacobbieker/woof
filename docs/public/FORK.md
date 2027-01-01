# The fork: specifics

This is the full account of what the fork adds to Recast WOOF, moved out of the
[README](../../README.md#this-fork), which keeps only an overview. Feature work records its
specifics here.

## Contents

- [Sync notes](#sync-notes)
- [Backends and build](#backends-and-build)
  - [An Apple-silicon backend (MLX/Metal)](#an-apple-silicon-backend-mlxmetal)
  - [A host (CPU) backend](#a-host-cpu-backend)
  - [One CUDA toolkit lookup](#one-cuda-toolkit-lookup)
  - [Free-threaded Pixi environments](#free-threaded-pixi-environments)
  - [Performance work](#performance-work)
  - [Continuous integration and releases](#continuous-integration-and-releases)
- [Corrections, exact mode and determinism](#corrections-exact-mode-and-determinism)
  - [Corrections of WRF/MPAS quirks, on by default (correct mode)](#corrections-of-wrfmpas-quirks-on-by-default-correct-mode)
  - [Observation-driven corrections, each opt-in and off by default](#observation-driven-corrections-each-opt-in-and-off-by-default)
  - [Run-to-run determinism is an opt-in](#run-to-run-determinism-is-an-opt-in)
- [WRF physics and the WRF reference](#wrf-physics-and-the-wrf-reference)
  - [Further WRF physics](#further-wrf-physics)
  - [WRF 4.8.1 as the reference (in progress)](#wrf-481-as-the-reference-in-progress)
  - [1,024-level columns on the WRF route](#1024-level-columns-on-the-wrf-route)
  - [256-level columns for WSM3, WSM5, WSM7, WDM5 and WDM7](#256-level-columns-for-wsm3-wsm5-wsm7-wdm5-and-wdm7)
  - [256-level columns for the GSFC shortwave scheme](#256-level-columns-for-the-gsfc-shortwave-scheme)
  - [256-level columns for GFDL Eta radiation](#256-level-columns-for-gfdl-eta-radiation)
  - [256-level columns for Fu-Liou-Gu radiation](#256-level-columns-for-fu-liou-gu-radiation)
  - [KF-family capped-downdraft rain floor is a quirk correction](#kf-family-capped-downdraft-rain-floor-is-a-quirk-correction)
  - [Clear-sky surface shortwave in history](#clear-sky-surface-shortwave-in-history)
  - [Dudhia shortwave: aerosol and eclipse inputs](#dudhia-shortwave-aerosol-and-eclipse-inputs)
- [Hex (MPAS) model](#hex-mpas-model)
  - [Hex (MPAS) parity with WRF's options](#hex-mpas-parity-with-wrfs-options)
  - [RUC hydraulic SPP on the RRFS route (`&spp config_spp_lsm`, correct mode)](#ruc-hydraulic-spp-on-the-rrfs-route-spp-config_spp_lsm-correct-mode)
  - [256-level hex member init and TC potential intensity](#256-level-hex-member-init-and-tc-potential-intensity)
  - [Late nests from a streamed parent](#late-nests-from-a-streamed-parent)
  - [Conditional nests (`[hex_nests]`): runs the look does not reach are refused](#conditional-nests-hex_nests-runs-the-look-does-not-reach-are-refused)
  - [Moving the hex fine region on conditions](#moving-the-hex-fine-region-on-conditions)
  - [SPPT/SKEB on the simplified (T1) physics step (opt-in)](#spptskeb-on-the-simplified-t1-physics-step-opt-in)
  - [Hex warm-pool cumulus bias and the New Tiedtke opt-in](#hex-warm-pool-cumulus-bias-and-the-new-tiedtke-opt-in)
  - [Digital filter initialisation on hex (opt-in: DFL, DDFI, TDFI)](#digital-filter-initialisation-on-hex-opt-in-dfl-ddfi-tdfi)
  - [Moisture advection for the column suites' cumulus schemes (default change)](#moisture-advection-for-the-column-suites-cumulus-schemes-default-change)
  - [Thompson cloud-collection table overrun (OB1)](#thompson-cloud-collection-table-overrun-ob1)
  - [Kain-Fritsch lookup-table overrun (OB2)](#kain-fritsch-lookup-table-overrun-ob2)
  - [Hex reads outside an allocation: refusals and zeroed scratch (W09)](#hex-reads-outside-an-allocation-refusals-and-zeroed-scratch-w09)
  - [Binary32 words of the GFS v17 physics kernels (reference fixtures)](#binary32-words-of-the-gfs-v17-physics-kernels-reference-fixtures)
  - [SCRIP and ESMF mesh files, and channel-shaped limited areas (opt-in)](#scrip-and-esmf-mesh-files-and-channel-shaped-limited-areas-opt-in)
- [Chemistry, smoke and fire](#chemistry-smoke-and-fire)
  - [Inventory temporal profiles](#inventory-temporal-profiles)
  - [WRF-Chem gas and aerosol chemistry](#wrf-chem-gas-and-aerosol-chemistry)
  - [Chemistry on the hex mesh](#chemistry-on-the-hex-mesh)
  - [Crown fire (opt-in, non-WRF)](#crown-fire-opt-in-non-wrf)
  - [Fire-nest sizing check before the run](#fire-nest-sizing-check-before-the-run)
  - [SFIRE on the hex mesh: a fire patch (in progress, opt-in)](#sfire-on-the-hex-mesh-a-fire-patch-in-progress-opt-in)
- [Coupled components (hydrology, ocean, sea ice, land ice)](#coupled-components-hydrology-ocean-sea-ice-land-ice)
  - [WRF-Hydro and NEMO coupling, as explicit opt-ins](#wrf-hydro-and-nemo-coupling-as-explicit-opt-ins)
  - [Noah-MP follows WRF 4.7.1's submodule (e5c0859), at the user's request](#noah-mp-follows-wrf-471s-submodule-e5c0859-at-the-users-request)
  - [Per-cell spacing for cumulus schemes on hex meshes (opt-in)](#per-cell-spacing-for-cumulus-schemes-on-hex-meshes-opt-in)
  - [Blowing-snow sublimation (opt-in, not WRF)](#blowing-snow-sublimation-opt-in-not-wrf)
  - [MPAS-Ocean, MPAS-Seaice and MALI land ice](#mpas-ocean-mpas-seaice-and-mali-land-ice)
  - [Hex atmosphere + MPAS-Ocean (X1, experimental, opt-in)](#hex-atmosphere--mpas-ocean-x1-experimental-opt-in)
- [Terrain, buildings and LES](#terrain-buildings-and-les)
  - [Terrain: GEM-15 (experimental)](#terrain-gem-15-experimental)
  - [Building morphology (opt-in input)](#building-morphology-opt-in-input)
  - [Resolved buildings in LES (`obstacle_opt = 1`, opt-in)](#resolved-buildings-in-les-obstacle_opt--1-opt-in)
  - [Chem kept out of resolved buildings (`obstacle_opt = 2`, opt-in)](#chem-kept-out-of-resolved-buildings-obstacle_opt--2-opt-in)
  - [Height-dependent resolution](#height-dependent-resolution)
  - [Terrain drag on nests](#terrain-drag-on-nests)
- [Data assimilation and observations](#data-assimilation-and-observations)
  - [A plan, not yet code, for gradients and hybrid physics](#a-plan-not-yet-code-for-gradients-and-hybrid-physics)
  - [LETKF host solve on every core by default (Linux)](#letkf-host-solve-on-every-core-by-default-linux)
  - [Variational data assimilation (planned; first pieces landing)](#variational-data-assimilation-planned-first-pieces-landing)
  - [Lightning and IR cloud analysis for storm-resolving cycles (experimental)](#lightning-and-ir-cloud-analysis-for-storm-resolving-cycles-experimental)
  - [SatWeave imager reader (opt-in; in progress)](#satweave-imager-reader-opt-in-in-progress)
  - [WIS2 observation reader (opt-in; in-situ families first)](#wis2-observation-reader-opt-in-in-situ-families-first)
  - [Radar ducting diagnostic](#radar-ducting-diagnostic)
  - [Observation referees for MPAS-layout history](#observation-referees-for-mpas-layout-history)
  - [Irradiance verification against NREL NSRDB](#irradiance-verification-against-nrel-nsrdb)
  - [Satellite precipitation verification: CMORPH CDR](#satellite-precipitation-verification-cmorph-cdr)
  - [Snow and ice verification harness](#snow-and-ice-verification-harness)
  - [Convective cell growth: width, depth and environment (opt-in)](#convective-cell-growth-width-depth-and-environment-opt-in)
- [Ensembles and machine learning](#ensembles-and-machine-learning)
  - [Adaptive ensemble member count (opt-in)](#adaptive-ensemble-member-count-opt-in)
  - [Branched surface-state ensembles (opt-in)](#branched-surface-state-ensembles-opt-in)
  - [ML ensemble members (opt-in)](#ml-ensemble-members-opt-in)
  - [Earth-2 models on Earth2Studio 1.0](#earth-2-models-on-earth2studio-10)
  - [HealDA v2 observation-only analysis (opt-in source)](#healda-v2-observation-only-analysis-opt-in-source)
  - [WIS2 observations for HealDA v2 and the other Earth2Studio DA models (opt-in)](#wis2-observations-for-healda-v2-and-the-other-earth2studio-da-models-opt-in)
  - [WIS2 live feed (opt-in)](#wis2-live-feed-opt-in)
  - [AIDA (WindBorne WeatherMesh-5c) analysis (opt-in source, CUDA only)](#aida-windborne-weathermesh-5c-analysis-opt-in-source-cuda-only)
  - [Off-cycle Earth-2 analyses (any minute)](#off-cycle-earth-2-analyses-any-minute)
  - [Earth-2 analysis ensembles (opt-in)](#earth-2-analysis-ensembles-opt-in)
  - [Calibrated ensemble products (opt-in)](#calibrated-ensemble-products-opt-in)
  - [Neural-network column physics (opt-in, inference only; in progress)](#neural-network-column-physics-opt-in-inference-only-in-progress)
- [Data sources, products and tooling](#data-sources-products-and-tooling)
  - [More data sources](#more-data-sources)
  - [GFS lake and snow choices on a downloaded run](#gfs-lake-and-snow-choices-on-a-downloaded-run)
  - [Applied tooling](#applied-tooling)
  - [PV power conversion (opt-in, non-WRF)](#pv-power-conversion-opt-in-non-wrf)
  - [Precipitation-type algorithms and the Cobb snow ratio (opt-in)](#precipitation-type-algorithms-and-the-cobb-snow-ratio)
  - [Per-level interval-mean wind (opt-in, non-WRF)](#per-level-interval-mean-wind-opt-in-non-wrf)
  - [ERA5-style names in the Icechunk store](#era5-style-names-in-the-icechunk-store)
  - [A run's full config is stored in its Icechunk store](#a-runs-full-config-is-stored-in-its-icechunk-store)
  - [Lakes](#lakes)
  - [Space weather (opt-in, beyond WRF/MPAS)](#space-weather-opt-in-beyond-wrfmpas)
  - [WRF-Solar station rows](#wrf-solar-station-rows)
  - [Ruiz-Arias direct/diffuse split (Dudhia, GSFC)](#ruiz-arias-directdiffuse-split-dudhia-gsfc)
  - [Station-file checks](#station-file-checks)
  - [How long a run takes (`woof estimate`)](#how-long-a-run-takes-woof-estimate)
  - [Packing runs onto cards (`woof pack-plan`)](#packing-runs-onto-cards-woof-pack-plan)
- [Licensing and opt-ins](#licensing-and-opt-ins)
- [Install on a Mac](#install-on-a-mac)
- [Limitations of the MLX backend](#limitations-of-the-mlx-backend)
- [Limitations of the host backend](#limitations-of-the-host-backend)

## Sync notes

Everything above describes Recast WOOF, and is kept as upstream wrote it.
This section is the fork's own. The fork carries upstream WOOF 1.2.13 and adds
the work below on top of it. It does not change upstream's defaults: each new
option is off until selected, and a configuration that selects none of them
runs as upstream's does. The section is grouped by area, and where
something is partial it says so. Every merge into the fork's `main` is tagged and released on GitHub as a
new `metal-woof` build (`metal-vX.Y.Z.N`); PyPI gets the newest one daily. The fork's own changes are recorded
in [FORK-CHANGELOG.md](../../FORK-CHANGELOG.md).

Upstream now covers several things this section once listed as the fork's:
storm-following nests and storm-following hex regions (with HAFS starts and
storm merge), coupled ocean waves (CUDA, Metal and the CPU backend) and storm
surge (CUDA and AMD only: Metal and the CPU backend refuse it by name), a GPU
mixed-layer ocean
and sea ice, coupled hydrology over a NextGen hydrofabric, HRRR-Smoke and
aerosol transport, and its own wiring of `use_theta_m`, FARMS, MAD-WRF and
Deng shallow cumulus. Where both existed, upstream's keys are the ones to use.

Notes on the 1.2.0 to 1.2.13 syncs:

- Upstream 1.2.13 (gpuwm 3.1.0, gpuwm-hex 0.8.0) comes in as shipped,
  its changed default forecasts and analyses included. Prepared starts made
  by 1.2.11 or older are refused: prepare them again. Where upstream now
  repairs a fault the fork also corrects, upstream's repair is the one that
  acts. Exact mode leaves the new upstream repairs out. The optional
  `gpu-cu12` and `gpu-cu13` extras pull NVIDIA's NCCL through pip; no wheel
  or container image of this fork carries it.
- Upstream 1.2.11 (WOOF-RDA; the engines are 1.2.10's) comes in as shipped,
  its changed default analyses included. The fork's own recipes follow it:
  they write the forecast's state plus the change (`write_mode:
  incremental`), WIS2 and PrepBUFR aircraft go to the slot nearest their
  own time, and lightning reads the levels between -10 and -30 C, so
  `observations.column_levels` now sets the layers of the MTG FCI
  water-vapour term only. GOES channels use upstream's new
  radiative-transfer operator; FCI keeps the fork's layer proxy.
  `--max-vram-gib` also holds on Metal: MLX's own count takes the place
  of NVIDIA's driver library, and past the limit MLX first gives its
  cached buffers back. Composite reflectivity, occultations and the 2 m
  humidity of WIS2 and PrepBUFR carry upstream's corrections too.

- Upstream 1.2.10 (gpuwm 3.0.18, gpuwm-hex 0.7.13) comes in as shipped,
  its default-forecast changes included (the MYNN, RUC, HRRR-start, soil
  and hex changes its changelog lists). Fork deltas kept on top:
  the closed Thompson limiter forms supersede correction FQ5
  inside the limiter blocks they replace; the fork's corridor
  `--experiment-config` sits beside upstream's `--lifecycle-config`; and
  the domain wizard writes upstream's corridor flags.

- Upstream 1.2.8 and 1.2.9 (patches; engines and forecasts unchanged; only
  WOOF-RDA changes) are taken as shipped: the global ingest reads the GDAS
  aircraft dumps and screens stuck aircraft temperatures, the global cost
  drops upper-air winds 25 m/s from the background, one failed rank stops
  every rank, the tape arena is sized against the card, the tape can spill to
  disk and a host short of memory is named, the dynamics reverse is cut word
  for word, and the opt-in `sharp-acars`, `torch-4dvar`, `torch-frames` and
  `torch-maps` commands arrive.

  Fork deltas kept on top: the regional aircraft-profile term leaves out the
  aircraft files of the fork's `build-wis2` and `build-prepbufr` (read by the
  fork's own `include_acars` term); the one-rank (Metal) global run keeps its
  in-process path beside the rank stop; the host-memory check reads `vm_stat`
  on a Mac.
- Upstream 1.2.7 (patch on 1.2.6; engines and forecasts unchanged) is taken
  as shipped (user decision 2026-12-17):
  - every WOOF-RDA reverse scatter-add (regional `4dvar`, the analysis split
    over cards, `global_4dvar`) sums in one fixed order
    (`woof_rda/engines/det_scatter.py`), with no switch, so the gradient and
    the analysis repeat bit for bit. This is the one exception to the fork's
    "fastest by default, determinism opt-in" rule: upstream measured it at
    about the cost of the atomics. The fork's own ordered variants (#1318)
    give way to it, and `WOOF_DETERMINISTIC=1` no longer changes WOOF-RDA;
  - the global driver's default card budget is 60 GiB a rank (was 92);
  - a difference check that judges no point fails;
  - `4dvar` reads `woof rda build-obs`'s training stations and its radar
    window folder (it analysed neither before);
  - `--gpu`/`--gpus` count the cards `CUDA_VISIBLE_DEVICES` leaves visible;
  - a dynamics step's reverse tape is kept in one window where it fits;
  - a hex work folder moved after its stages ran is read from where it is;
  - CuPy is held below 14.3.

  Fork deltas kept on top: a recipe that names its surface source still
  reads only that builder's file (no build-obs fallback); the Metal card
  path and the fork's card-sized `--phase da` budget stay.
- Upstream 1.2.5 and 1.2.6 change only WOOF-RDA (`recast-woof-rda`). `recast-woof`
  and `recast-woof-data` change only their version, and the engines and
  forecasts are unchanged (gpuwm 3.0.14, gpuwm-hex 0.7.6). The fork takes
  the 1.2.5 and 1.2.6 RDA defaults as shipped (user decision 2026-12-17), so every
  `4dvar` and `fast` analysis, the fork's area, global, composite-radar
  and radio-occultation recipes included, changes from 1.2.4's:
  - corrected gradients;
  - momentum mixing differentiated in the reverse;
  - gradient-spike limiting;
  - the rain-number floor and ice-number split in the inner model, and a
    drop number for trace rain in the analysis;
  - the global driver's transport limiter differentiated
    (`--freeze-fct-limiter-ad` holds it);
  - `WOOF_RDA_RELEASE_LOCAL_MEMORY=1`;
  - observation times off a model step refused;
  - (1.2.6) the transport limiter's bounds held along the trajectory in the
    reverse (`WOOF_RDA_HOLD_FCT_BOUNDS=0` or `hold_fct_bounds_ad: false`
    differentiates them as 1.2.5 did);
  - (1.2.6) the global driver rejects a trial step that breaks the model.

  Fork deltas layered on top:
  - The multi-card `distributed_4dvar` defaults its per-rank card budget to
    60 GiB (it was 88), as 1.2.7 did for `global_4dvar`: at 64 or more the
    tape arena leaves no room for step scratch over halos. `woof rda global`
    without `--max-vram-gib` passes the driver 60 GiB, or the floor of the
    free memory when that is smaller (it passed the floor of the free memory,
    64 or more on big cards).
  - `WOOF_DETERMINISTIC=1` also ordered 1.2.5's new observation-operator
    scatter-adds (superseded by 1.2.7's fixed order).
  - 1.2.5's mesh-sized card budget (`woof_rda.vram_need`) replaces the
    fork's own default budget, and `--phase da` called directly takes it
    too. Metal sizing goes through `woof_rda.device` as before.
  - A recipe that names its surface source (`observations.sources.surface`)
    still reads that builder's one file. A recipe with MTG LI lightning
    reads its one lightning file. Otherwise every file of a family is read,
    as 1.2.5 does.
  - 1.2.5's lightning loop uses the fork's spherical locator.
  - 1.2.5's content-keyed SoA gather-table cache replaces the fork's
    (#1299, `WOOF_RDA_SOA_CANON` is gone).

  The composite-radar stage-2 weight of 0.20 (#1334) was tuned on 1.2.4's
  gradients and is kept until it is re-tuned.
- Upstream 1.2.3 and 1.2.4 (gpuwm 3.0.14, gpuwm-hex 0.7.6) come in as
  upstream ships them, defaults included. WOOF-ArWen's fast numerics
  defaults (fast RRTMG, Thompson fast `pow`, fast acoustic, advection and
  deformation) are on at every door. `WOOF_FAST_DEFAULTS=0` restores the
  1.2.2 default path. A plain hex `gfs_v17` run takes the binary32 GFS
  state (`GPUWM_HEX_GFS_V17_FAST_DEFAULT=0` restores binary64). Strict
  numerics and exact mode (`GPUWM_WRF_EXACT=1`) keep the ordinary kernels,
  so the fork's word-exact parity gates are unchanged. WOOF-RDA
  (`recast-woof-rda`, `pip install "recast-woof[rda]"`, the `rda`
  subcommand of `woof`) comes in unchanged, next to the fork's own data assimilation
  (WRFDA 4D-Var, hex var). RDA is installed from source on the fork
  (`pixi install -e rda`, or `-e rda-cpu` for the card-free tests; no RDA
  wheel is built or published from the fork, and `publish-rda.yml` stays
  upstream's file, inert here). The Metal port is under way: RDA sizes
  the device through `woof_rda.device` (nvidia-smi on CUDA, unchanged; on
  Metal the Apple GPU's working set capped by the host's available
  memory), and refuses its multi-card pieces on Metal by name (`--gpus`
  with two cards, the `ShmComm` halo communicator of the distributed
  4dvar and the 8-card global driver). The global 4D-Var driver
  (`native_15km_8gpu_4dvar`) also takes one device (`--gpus 0`): the whole
  mesh runs in-process with a one-rank communicator and no partition, on
  Metal or one CUDA card; a 120 km global analysis (30 min, 6 L-BFGS
  iterations, J -18.1%) took 166 s on an M3 Max and 108 s on an A6000. The `fast` engine's operators run
  on Metal (`pixi install -e rda-mlx`; in strict numerics the B, continuity
  and trajectory operators are word-identical to CUDA's, TEMPO's within
  9 ulp), and a whole README fast cycle (two DA windows, a 2 h forecast,
  94,592 cells) completed on an M3 Max in 2,768 s against 1,137 s on an
  A6000. On a Mac the hrrrv5 forecast needs the opt-in glibc TEMPO tables
  (`WOOF_TEMPO_GLIBC_TABLES`) or the opt-in native macOS maths
  (`WOOF_MAC_NATIVE_LIBM=1`; see Licensing and opt-ins): by default it
  refuses on macOS because `tempo_table_compute` there gives Apple-libm
  words. Upstream's default `history_codec: deflate-fast` needs a stream
  bridge the fork does not build (WOOF-RDA falls back to `deflate` with a warning). RDA's
  forecast legs take `woof rda run --physics-mode correct|exact` (default
  `correct`) and record the mode, the hrrrv5 corrections applied and
  upstream's set in the cycle receipt (`physics_mode`). `exact` is the
  forecast upstream RDA 1.2.4 to 1.2.6 ran (its door default, correct mode with
  RC1 and TP4-TP7), not the hex door's `--physics-mode exact`; it is
  refused by name if the fork's route ever applies a different set. On
  today's tree the two modes run the same forecast. A recipe names its
  region with a top-level `region` key (`woof_rda.regions`): `conus`
  (the default, so upstream's recipes keep upstream's guard and refusal
  words), `europe`, `southern_africa`, or a mapping with its own box,
  radar network (`nexrad` or none) and engines. The built-in `nexrad`
  region runs the fast engine at every Level II WSR-88D, the lower 48
  and Alaska, Hawaii, Puerto Rico, Guam, Korea and Okinawa:
  `woof rda run --engine fast --background gfs|ifs|ifs-0p1` (init and
  boundaries from `woof hex regional --source ...`) takes
  `fast_nexrad_2026-12-15.yaml` (spherical locator), and HRRR stays
  the fast default. Gates behind a hill are left out at all of these
  sites (`WOOF_RDA_OUTLYING_HILLS=0`: only in the lower 48, as before).
  `woof rda build-obs --mesh-receipt R` dealiases
  against the init's winds instead of HRRR (the VAD stays the fallback)
  and, off the IEM ASOS states, reads surface stations from WIS2, else
  GDAS PrepBUFR (`--surface-source`). A region without radar
  runs the 4dvar engine only, and outside CONUS it needs a non-HRRR
  background; the cycle receipt records the region. Any other area
  runs without a recipe of its own: `woof rda run --engine 4dvar --area
  box:W,E,S,N|circle:LAT,LON,RADIUS_KM|cap:N|S,LAT` (and `--area` on
  `build-wis2`/`build-mtg`/`build-geo-wv`) takes the any-area recipe
  `4dvar_area_ifs_2026-12-13.yaml` (`region: area`; the southern-Africa
  recipe but for its region), and `woof rda coverage --area ...` reports
  which engine, backgrounds, geostationary imagers and lightning sensors
  serve the area before a run. A cycle outside CONUS with no
  observation at all is refused by name. An area across the 180th
  meridian, over every longitude (a polar cap) or poleward of 68
  degrees takes the spherical any-area recipe
  `4dvar_area_spherical_ifs_2026-12-13.yaml` by itself: its
  `observations.locator: spherical` places observations on the unit
  sphere with upstream's distance gates read as great-circle degrees,
  and `observations.qc_limits` lets the surface temperature check reach
  a polar winter (180 K; upstream's 230 K stays the default). Every
  other area keeps upstream's planar locator, word for word. A global
  area runs the global 4D-Var on one device: `woof rda run --engine
  4dvar --area global --start T0 --out-dir D` takes the mesh and its
  init from a `woof hex global ... --stage init` work directory
  (`--hex-work-dir`, or `--grid-nc` with `--init-nc`; the init must be
  valid at T0) and GDAS observations from `--raw-dir` (prepbufr and
  GPS-RO BUFR, ingested over T0 +- 3 h) or `--obs-dir` (the ingested
  `global_*.npz`), and runs `native_15km_8gpu_4dvar --gpus <--gpu>` as a
  subprocess (30 min window, dt 6 s per km of spacing up to 300 s, 6
  L-BFGS iterations; `--window-minutes`, `--dt-s`, `--max-iters`). There
  is no forecast leg. Before the launch it estimates the device memory
  of the window (the GFS v17 window estimator's growth, scaled to the
  measured 120 km run on that backend) and refuses by name, with the
  cells, the GiB needed and the GiB available, when it does not fit (the 15 km
  mesh fits no single device).
  It writes `global_cycle_receipt.json` (area, mesh, observations in
  the window and assimilated, J and Jo reduction, device, wall, peak
  memory of the driver process), and `woof rda coverage --area global`
  says what the run needs and the memory per mesh. A window without any
  observation, an init from another time, the regional engine's flags
  and the fast engine are refused by name. The global run also takes and gives the hex
  analysis bundle (RH1, fork wrapper `woof/rda_bundle.py`; WOOF-RDA is
  unchanged): `woof rda run --engine 4dvar --area global --bundle-in B
  --bundle-out O` starts RDA from an init-form bundle's state on its own
  mesh (its carried grid, `--start` its valid time) and writes RDA's
  `analysis.nc` as bundle O on the same mesh, static and physics
  (`--bundle-iau-window S` adds the increment for IAU), so a hex
  forecast or a `woof hex var` cycle starts from RDA's analysis.
  Without `--bundle-in` the bundle is made from `--grid-nc`/`--init-nc`.
  An mpasout-form bundle and the regional engines are refused by name;
  the flags work through `woof rda`, not the `woof-rda` script. The 4dvar engine
  also starts from the fork's global backgrounds (`--background ifs`,
  `ifs-0p1` or `gfs`, `woof_rda.backgrounds`) with a recipe that admits
  them: `4dvar_europe_ifs_2026-12-13.yaml` and
  `4dvar_southern_africa_ifs_2026-12-13.yaml` (no radar terms; locked in
  their own `FORK_CONFIG_SHA256SUMS.json`). There the water-vapour and
  lightning terms read Meteosat Third Generation instead of GOES
  (`observations.mtg_fci_clear_wv`, `mtg_li_lightning`):
  `woof rda build-mtg li` turns LI L2 flashes from `bkr/geo` into GLM's
  10 km, 5-minute flash extent density, `build-mtg fci-wv` writes FCI's
  clear-sky 6.3/7.3 um brightness temperatures, and `build-mtg fit-wv`
  fits the proxy's coefficient and layers against a background (no CRTM
  inside RDA). Anywhere else `woof rda build-geo-wv --area ...` writes the
  same file from the geostationary imager nearest nadir that has scans:
  GOES-East or GOES-West ABI, Himawari AHI, GK-2A AMI, MTG FCI or SEVIRI
  (`--satellite` picks one; each family's satellite follows the date). An
  imager with no scan in the window gives way to the next, and when none
  has one the builder refuses, naming each imager and why. The term reads
  this file when there is no FCI file. For lightning outside MTG's disk
  `woof rda build-glm --area ...` writes GLM's flash extent density
  (`goes<N>_glm_fed_<t0>.npz`, the GLM term's file) from GOES-East or
  GOES-West GLM L2 LCFA flashes in `bkr/geo` (`goes<N>_l2_points`,
  groups `glm_lcfa*`; an exception for GLM only, since `virtualized/` has
  no GLM product: every other GOES product comes only from
  `bkr/geo/virtualized/`; good-quality flashes, each lighting a disc of its
  `flash_area`), the GLM nearest nadir first (limit: GLM's 8 degree
  field of view, 66.9 degrees of zenith). The term reads it when there is
  no MTG LI file; upstream's CONUS recipes read it directly. Areas no
  GLM sees are refused by name: MTG LI where it sees, none over the poles,
  and none over east Asia and the west Pacific, where FY-4's LMI has no
  store (`woof rda coverage` lists it). Ground networks (ECCC, FMI,
  SMHI, DMI stores in `bkr/obs`) are not read yet.
  Their conventional observations come from the WIS2 archive
  (`woof rda build-wis2`, `bkr/obs/wis2.icechunk` through
  `woof.obs.wis2`'s QC): SYNOP, METAR, ship, buoy and scatterometer winds
  as surface stations, TEMP, PILOT and profiler levels as soundings, and
  aircraft and AMVs (thinned to 25 km) through upstream's upper-air term,
  with RDA's hashed 20% station holdout written apart (a held-out
  occultation is a whole profile), and GNSS radio occultation as
  refractivity profiles. `woof rda build-prepbufr --area ... --t0 ...`
  writes the same files from NCEP's GDAS dumps (`prepbufr` and
  `gpsro`, decoded by the global 4D-Var's reader, quality marks 0-3),
  fetched from NOMADS (the last days), NODD or the GDEX archive (1997
  on) in that order, or read from `--raw-dir`; a window with no dump,
  or a requested kind (`prepbufr`, `gpsro`) with no file at all, is
  refused by name, with each source's URL and failure reason. `woof rda run --area ... --radio-occultation`
  takes the any-area recipes of 2026-12-14
  (`4dvar_area_ifs_2026-12-14.yaml` and its spherical twin; without
  the flag the 2026-12-13 ones stay the defaults), which read
  `observations.sources` (surface and upper air from WIS2, else
  PrepBUFR; occultation from WIS2, else GDAS; one source per family,
  never both) and turn on `observations.gnss_ro`: refractivity between
  1 and 30 km above mean sea level, thinned to one level per 300 m of
  each profile, is `exp` of the interpolated `ln N` from the state's
  pressure, temperature and water vapour (the global operator's
  formula, its wet term ramped out from 7 to 9 km), Huber at 3 sigma
  with an error of 3% of N at the surface falling to 0.5% at 10 km,
  weighted `w_ro` (137 and 15 in the two stages). The cycle receipt
  records the files each family read and the occultation counts.
  The recipes without the flag read no occultation file, and pick the
  first `surface_dense_*`, `raob_*` and `acars_*` file by name as
  before (so with both builders' files in one directory they take
  PrepBUFR's; keep one builder per directory there). Upstream's recipes
  still refuse `include_raob`/`include_acars`, and no CONUS recipe
  reads either builder's new files.
  Radar outside the United States comes from 2-D composites:
  `woof rda build-composite --t0 ... --area ... [--source auto|opera|norway|uk]`
  writes `composite_dbz_<source>_<t0>.npz` (5-minute slots, a lat/lon
  grid, dBZ, no-echo and coverage masks) from `bkr/precipradar`: the
  OPERA maximum-reflectivity composite (2025-01 to 2026-11-11; its store
  merges nodata and undetect, so no echo is rebuilt from a 24 h
  footprint), the MET Norway Nordic composite and the Met Office UK
  rain-rate composite (as dBZ through Z = 200 R^1.6, 2 dBZ extra error).
  FMI and Sweden are refused by name (no usable composite store).
  `woof rda run --area ... --composite-radar` takes the 2026-12-15
  any-area recipes (`observations.composite_dbz`; the 2026-12-13 ones
  stay the defaults), whose stage-2 term compares the engine's TEMPO
  reflectivity (the NEXRAD Z term's operator and adjoint) as each
  product defines it (OPERA: column maximum; Nordic and UK: maximum
  below 3 km) with the composite, Huber at 5 dBZ for echo, the clear-air
  rule for no echo. `woof rda run --area ... --radio-occultation --composite-radar` takes the combined
  `4dvar_area_ro_radar_ifs_2026-12-15.yaml` recipe (and its spherical twin): the radio-occultation recipe's settings
  with the composite term at 0.20. `woof rda coverage` names the composites over an
  area. The term's stage-2 weights are 0.20 (error inflated from 5 to about 11 dBZ:
  representativeness of a 2 km composite against a 3 km model, and the
  4 slots of a window sharing one error). At 1.0 it dominated stage 2 and
  worsened the conventional fit on the pb gate (upper-air winds 24.4k vs
  21.2k without it, surface 9.6k vs 8.0k); at 0.20 they are 22.3k and
  7.8k while the composite misfit still falls. The term stays opt-in. The mesh receipt
  records the regional door's start and boundary sources, a global
  background refuses a receipt from another source or a cold start not
  valid in the window. By default (correct mode) a global background
  instead spins up: `woof rda run --spinup-hours H` (default 12; 0 with
  `--physics-mode exact`, an upstream background, or `--ctrl-dir`,
  `--bg-beg`, `--bg-end` or `--restart-from`, which supply the window's
  background) takes a receipt whose init is valid H hours before the
  window starts (build it with `woof hex regional --cycle C --lead-hours
  L`), runs the hex forecast from there through the window into
  `OUT_DIR/spinup` with the free forecast's suite and physics mode and a
  history every window, and takes the window's background from that
  control run as `--ctrl-dir` would. `--spinup-hours 0` opts out (the
  cold start in the window); H is a whole number of windows, and an
  explicit H is refused with `--ctrl-dir`, `--bg-beg`, `--bg-end`,
  `--restart-from` or an upstream background. The cycle receipt records
  `spinup_hours`, `spinup_source` (`default` or `explicit`) and, for a
  spin-up, `spinup`. With the IFS 00Z cycle, no DA, scored 12-18Z (FSS of
  FCI BT <= 235 K at 31 km / lightning FSS at 35 km), the 12 h spin-up
  beat or tied the 12Z cold start on every case: Northern Cape
  2026-02-09 0.133/0.416 vs 0.049/0.229; NE France 2026-07-17
  0.136/0.228 vs 0.015/0.174; Chad Sahel MCS 2026-07-17 0.421/0.541 vs
  0.283/0.382; Zambia 2026-11-20 0.283/0.136 vs 0.087/0.144 (lightning a
  tie within noise). A 6 h spin-up gave 0.055/0.240, 0.054/0.156,
  0.396/0.543 and 0.333/0.212. Background by date (opt-in): the any-area
  recipes also admit `--background era5` (ERA5 through the regional
  door's `era5` row, 1940 on; hourly analyses with no forecast hours, so
  every hour of the run must already be archived, about a week behind
  real time), and `--background auto` takes the first source row that
  reaches the run's dates among the backgrounds the recipe admits:
  `ifs-0p1` (from the 2026-10-20 12Z run), `ifs-gfs-top` (IFS below 50
  hPa, GFS above; from the 2024-02-28 12Z run, 00/12Z only, the first
  run in the `ifs/0p25/oper` layout the row reads; before the
  2024-12-02 18Z run, which first published surface geopotential, it
  takes the terrain from the 2024-12-03 00Z run, as the `ifs` row does),
  `gfs` (AWS from
  2021, NSF NCAR GDEX from 2015-01-15, 3-hourly leads only, so the
  regional door needs `--boundary-interval-hours 3`, which the coverage
  report's build line names) and then `era5`. It never takes
  the 13-level `ifs` row, whose 50 hPa top fails some starts. The run
  refuses a mesh receipt built from another row (a row with the same
  data, `gfs-gdex`, `gfs-rrfs` or `era5-cds`, is accepted), and a date no
  row reaches (before its archive, not posted yet, a lead its cycles do
  not post, or a time in the future), naming each row's reason, and writes its choice to
  `OUT_DIR/background_auto.json`. `woof rda coverage --area ... --start
  T [--spinup-hours H]` says which row `auto` takes, why each better one
  was passed over, and which conventional observations serve the date:
  the WIS2 archive from 2026-10-27, GDAS PrepBUFR (`woof rda
  build-prepbufr`) before it. The default background is unchanged (`ifs`
  with `--area`); the two any-area recipes' lock rows (and so the
  config SHA-256 their cycle receipts record) moved because their
  `backgrounds` lists gained `era5`. `woof rda mesh-receipt` without
  `--min-lbc-files` asks for 3 h of boundary files at their interval and
  at least 3 (4 hourly files, as before; 3 three-hourly ones). Without
  `--max-vram-gib`, the 4dvar's device-memory budget is upstream's 88 GiB,
  or the card's free memory less 3 GiB when that is smaller (a 48 GB card
  sized the adjoint tape for 88 GiB and ran out of memory); the budget
  only decides where the tape lives, and a run whose budget falls below
  the recipe's `hardware_gates.min_vram_gib` is refused. The runner's
  `--phase da` called directly uses the same default. The any-area
  recipes' floor is 40 GiB (it was 80): on a 48 GB A6000 their 3 km
  stage 2 peaked at 17.6-18.2 GB with a 40 or 44 GiB budget. Separately, `observations.column_levels: pressure` puts
  the MTG FCI water-vapour term on pressure layers instead of
  fixed level indices. On a high
  plateau (Tibet, the Andes, the ice sheets) the lower layers lie under the
  ground and `pressure` refuses; `woof rda run --column-levels pressure_agl`
  puts them relative to the ground instead (each level's median ratio to
  the lowest level's pressure, times that level's 979.7 hPa on the CONUS
  case the layers came from, so the CONUS case keeps upstream's indices;
  over sea-level ground the layers sit about 3% higher in pressure than
  `pressure` puts them; `build-mtg fit-wv --column-levels pressure_agl`
  fits in the same frame). The upper water-vapour layer then follows the
  ground too, which is a proxy's approximation, not radiative transfer.
  `woof rda run --forecast-suite hrrrv5-gf` (alias `cumulus`) or
  `hrrrv5-ntiedtke` runs the free forecast and spin-up as hrrrv5 with
  Grell-Freitas or New Tiedtke convection (`--physics
  config_convection_scheme=...` on hex's RRFS route; the rest of hrrrv5,
  its init and history stay), meant for meshes coarser than about 8 km;
  hrrrv5 stays every recipe's default except one case: an any-area run
  with no `--forecast-suite`, a cell spacing (5th percentile of the edge lengths, so a refined core vetoes it) of 9 km or more and a
  domain centre within 23.5 degrees of the equator runs `hrrrv5-gf`
  automatically (approved by the user; recorded as
  `run_selections.forecast_suite_auto` in the receipt; `--forecast-suite
  hrrrv5` opts out). hex's NOAA hrrrv5 deck already runs New Tiedtke on a
  12 km mesh through rrfs-workflow's conus12km row, which Grell-Freitas
  replaces. Both flags are opt-in, refused on upstream's recipes and with
  `--physics-mode exact` (the suite), refuse other names by name, and are
  recorded in the receipt (`run_selections`, `forecast_suite`). The 4dvar
  engine keeps every step's trajectory for the adjoint in pinned host
  memory (21.7 GB for a 15-minute window on a 35,874-cell mesh);
  `model.segment_steps: N` in a recipe (opt-in, default 0) instead keeps
  a checkpoint every N steps and replays each segment during the adjoint,
  which took the DA's host memory from 23.5 GB to 7.8 GB at N = 6 for
  26% more DA wall time on an A6000 (the analysis is not word-identical,
  because the 4dvar adjoint's atomics already vary run to run). With
  segmented replay on, `model.tier1_ring: true` (opt-in, default off)
  also keeps the whole window's checkpoints on the card, so the adjoint
  skips the replay, but only when the adjoint's measured per-step
  working set (counted twice, plus a margin) and the ring fit in what
  the card can give. Otherwise it is refused for that solve, with a log
  line, and the window is replayed. On the shared 48 GB A6000 the first
  stage of the southern Africa recipe takes the ring and the second
  stage is refused. The fork
  keeps three variational systems and they do not share an analysis:
  WOOF-RDA (upstream's FP32 nonlinear 4D-Var on hex meshes, radar first,
  speed over parity), `woof var` (the WRFDA 4.7.1/4.8.1 port on WRF
  grids, word-exact or tolerance gates; [docs/var.md](../var.md)) and
  hex var (`woof.hex.var`, MPAS-JEDI parity on hex meshes, under
  construction). Hex var reuses RDA's pieces instead of porting new ones:
  its production B will be RDA's `MultiScaleMpasB`, a single-precision
  4D-Var route will wrap RDA's adjoint, the global components are reused
  as building blocks, and RDA's water-vapour and lightning proxies stay
  inside RDA (the fork's CRTM and WRFDA lightning operators serve
  `woof var` and hex var). See docs/dev/WRFDA-4DVAR-PLAN.md, "WOOF-RDA
  and the fork's DA". The
  upstream fast-libm WSM6 form (`kernels/fast/wsm6.cu.diff`, opt-in) is
  rebased onto the fork's 256-level `wsm6.cu`. Upstream's fused fast
  slow-forcing kernel stands down on specified boundaries in correct mode
  (FQ17), where it lacks the fork's x fourth-order edge arm. The rk3 CUDA
  graph (`WOOF_RK3_GRAPH=1`) now carries the fork's batched launches by
  dt pointer, so adaptive-dt replays match eager words.
- Upstream 1.2.1 (gpuwm 3.0.9, gpuwm-hex 0.7.3) comes in as upstream
  ships it: the opt-in `GPUWM_FWD_SPEED=1` regional speed folds
  (`woof.core.regional_speed`, off by default and refused in exact
  numerics), the opt-in step timer (`WOOF_STEP_TIMING`), the GFS v17
  speed and adjoint work, `woof hex doctor` exiting 0 before
  `fetch-geog`, and wind barbs clipped to the domain. The fork's
  schedule runner carries upstream's step timer; YSU's `out` buffers and
  the fork's `surface_heat_exner` (FQ2) combine. The opt-in speed folds
  have not been checked on Metal.
- Upstream 1.2.2 (gpuwm 3.0.10) comes in as shipped: `woof adjoint-test`
  and `woof sensitivity` run on a card architecture their kernels were not
  checked on with one warning line instead of refusing, and global
  `gfs_v17` fast mode loses its shape list.
- The regional adjoint (`woof adjoint-test`, `woof sensitivity`) runs on
  Metal, gated on `storm32`, the generated YSU adjoint (`ysu_480_ad`)
  included.
- Where the fork and upstream 1.2.0 fixed the same thing, the fork now uses
  upstream's code: among others the typed `StepStabilityError` and
  `DeferredHealthError` (in `woof.core.health`; `woof.core.lagged_health`
  re-exports the error for old imports), the SATMEDMF held-rate names, the
  frame-ring launch, the MYNN arena layout, the ICON-EU/D2 DWD v1 rows, the
  ACSPO lake-temperature sources, the island-column RUC soil fix and the
  Rainier snow ceiling.
- The fork's own `smag2d_w_faces` w-stress route is gone; upstream's
  `smag2d_wfaces` replaces it. Upstream leaves it opt-in; the fork runs it
  by default (`GPUWM_SMAG_W_STRESS_CACHE=0` restores the per-point
  `wrf_smag_hd_w`), with the same words.
- Fork behaviour upstream lacks stays on top of upstream's code: 256-level
  RTE+RRTMGP and legacy-LW radiation, the KF capped-downdraft rain floor
  as correction FQ11, the source.coop archive rung of the `icon-global`
  and `icon-global-ml` rows (upstream's row form), ERA5 lake-state chains,
  the SNODAS init cap and the HAILCAST `wrf_481` generation (now on
  upstream's column workspace).
- AFWA precipitation type: exact mode finds the cloud top as WRF does
  (upstream 1.2.0's literal reading); corrected mode keeps the evident
  intent through correction FQ18 (`afwa_ptype_cloud_top_intent`).
- Upstream 1.2.0's GFS v17 units `gfs_rrtmgp`, `gfs_radiation_inputs`,
  `gfs_v17_start` and `gfs_rrtmgp_fast` run on Metal. In strict numerics
  their words are CUDA's, except where CUDA's libdevice `pow`, `logf` or
  `cosf` rounds differently. The cold start's indexed remap and the fused
  MERRA-2 fast-radiation kernel compile on Metal but are not yet checked
  against CUDA there. The GFS v17 radiation AD twins do not run on Metal
  yet: the translator refuses the tape scalar's `AV::operator=` (it
  needs threadgroup resources and has no function spelling). Their
  sweep no longer needs a float64 atomic add: leaf adjoints, like the LTS
  interface receipt sums, add in one fixed order on CUDA and Metal.
- The `gfs_v17` column check's tangent test is stricter than upstream's.
  Upstream scores each pair by the step size whose ratio is closest to 1,
  so at one size the centred difference's truncation could cancel a
  tangent error: a tangent wrong by 1e-5 passed for about half of the
  random directions. Here each size's ratio counts only as far as the
  finer sizes and the Richardson extrapolation agree with it on the same
  words. On toy slots, tangent errors of 2e-6 and more now fail for all
  32 directions tried, on CUDA and on Metal. An error of exactly 1e-6
  sits on the 1e-6 bar and can still pass. A finer size is not read on
  words where the forward alone shows its step crossing a switch: TEMPO
  crosses switches at h = 1e-5 that h = 1e-4 misses, and without this a
  correct tangent failed on real columns. The tangent is never used to
  pick those words. On a stand-in pool built by woof (not NOAA's
  reference pool), mp_tempo now passes on all 2048 columns (worst
  2.8e-7; before this change it failed at 1.05e2), and every other
  slot's verdicts on all 2048 columns are unchanged. The other gates that
  took the closest size (the hand-over, the drag pool, the radiation
  proof, the surface twins and the carried radiation step) now read their
  pairs by the same rule; on the stand-in pool no verdict changed. The
  pointwise "below rounding" acceptance is tighter too: a band the forward
  jumps in at one step size no longer lifts the rounding allowance of the
  other sizes, and a size whose differing words are all "explained as a
  switch" no longer passes a pair beside sizes that read the error. A
  tangent wrong by 5e-6 or 1e-5 on one or four words beside jump bands
  now fails for all 32 directions tried (it passed for 20 and 3 of 32).
  Pairs whose tangent is under binary64's own rounding (no step size can
  resolve a 1e-5 error) can still pass; only higher precision judges those.
  The hand-over gate also masks its `max(qv, 0)` kink from the forward
  alone (`scal:qv` read 1.9e-4, now 1e-11).

Notes on the 1.1.7 sync:

- Upstream 1.1.7 removed `woof local-da`. The fork keeps it, with its
  tests, and it runs as before.
- The fork takes upstream 1.1.7's correct mode (`physics.mode`
  `correct`/`exact`) and its default-on corrections as upstream ships them.
  The fork's own quirk corrections follow the same switch: on in correct
  mode (the default), off in exact mode.
- Upstream WOOF's ids IN7, RP9, RP10, RP11 and RP12 name other faults
  than the fork's findings of those names did. The fork's are now FQ34
  (RUC soil rescale), FQ35 (MPAS-route qsat pole guard), FQ36 (sea-ice
  nudging regime), FQ37 and FQ38 (Noah-MP v5.0 dynamic VIC). These are
  user-visible ID changes.

## Backends and build

### An Apple-silicon backend (MLX/Metal)

`WOOF_BACKEND=mlx` runs the GPU
code on a Mac. The CUDA kernels are not rewritten by hand: each `.cu` unit
is translated to Metal when it first loads, and `import cupy` resolves to a
CuPy-compatible layer over MLX. CUDA runs exactly as before. Under strict
numerics, binary32 `pow` on Metal is WOOF's own correctly rounded `powf`,
so it carries no vendor code. Numerics come in two modes: strict
(`GPUWM_WRF_EXACT=1`, bit-exact software binary64, with exact
df64-seeded division and square root) and fast (the default, binary64
libm computed in df64). The WRF regional model runs on a Mac, and so
does the hex model, including its MPAS v8.4.2 suite route (R2); the hex
helper libraries are built from source on macOS: `pixi run -e mlx build-bridges`
builds every Rust bridge (the native build, the hex helpers, among them the
GSL drag's orographic statistics generator `rw_hex_ugwp_oro`, and the
system-netcdf `rw_mpas_stream` and `rw_mpas_physics_pool`, linked against the
environment's libnetcdf) into the gitignored `target/` dirs the doors search.
A parity ledger
(`tests/test_backend_parity_ledger.py`) records every MLX-against-CUDA
gap by name. Design and details:
[docs/dev/mlx-backend.md](../dev/mlx-backend.md); limits are under
"Limitations of the MLX backend" below.

A new kernel must translate to Metal, and that is checked without a Mac:
`tests/test_metal_translation_gate.py` translates woof's kernel
sources (it needs `libclang`), except those named with a reason in
`tools/metal_translation_unlisted.txt`, mostly files that compile only with
text their loader adds. It cannot see what only
Apple's compiler refuses; that still takes a run on a Mac. The first run found the
NextGen CFE runoff, SNICAR albedo with impurities (`opt_alb=3`), the vortex
initialiser and the hex tropical-cyclone potential intensity stopping at the
compiler; they translate now, and `tests/test_metal_reference_cases_gpu.py`
compares their numbers with CUDA's. NextGen's continuous routing
initialization is refused by name on Metal and on the CPU backend.

#### The GSL drag's orographic statistics from a source checkout

A GSL drag run (`config_gwdo_scheme='bl_ugwp_gwdo'`: `rrfs_v2_dev`,
`hrrrv5` and the other RRFS-shape suites) on a mesh RRFS publishes no
`<mesh>.ugwp_oro_data.nc` for has its twenty statistics (var2d, con, oa1-4,
ol1-4 at large and small scale) made by `woof.hex.ugwp_oro` with the generator
`rw_hex_ugwp_oro`. That generator came only in the Linux helper archive, so on
a source checkout, every Mac among them, such a run stopped with
"rw_hex_ugwp_oro is not installed". Its source is now in `rust/ugwp-oro`,
copied byte for byte from gpuwm-hex 0.8.0 (Apache-2.0; its crates.io
dependencies are MIT/Apache-2.0, listed in `rust/PROVENANCE.md`), and
`pixi run build-bridges` builds it. It is host code (Rust, every core): no
GPU and no backend difference. A build from source writes the published
0.8.0 Linux helper's words: 53,802 of 53,802 on the x1.2562 mesh, and
`components/hex/tests/test_ugwp_oro.py` holds them on a synthetic terrain.
It reads the 30-arc-second GMTED2010 terrain the static already reads
(`topo_gmted2010_30s`, from `woof fetch-geog`); no new dataset (its 2.5'
terrain is block means of the same 30" terrain).

Since 2026-12-26 the method is `hex-ugwp-oro/3` (gpuwm-hex 0.8.0), aligned
with MPAS-A v8.4.2's `mpas_gsl_oro_data_lg_scale.F`: the large-scale set comes
from unfiltered 2.5' terrain less the terrain the grid resolves, and the file
gains `elvmax` (21 fields). This changes default GSL drag results on every
mesh whose statistics woof makes. Files the old method (`hex-ugwp-oro/1`) made
are detected by the method their header records and made anew; one named with
`--orographic-statistics` is refused. The generator states its method
(`made_as`) and a program of another method is refused. Details and the
comparison with MPAS-A's own file are in `components/hex/docs/physics-suites.md`.

### A host (CPU) backend

`WOOF_BACKEND=host` runs the same GPU code on
any CPU. Each `.cu` unit is compiled by the host C++ compiler, and
`import cupy` resolves to a CuPy-compatible layer over NumPy. Barriers,
shuffles and votes among part of a warp run as on a card. It is never
selected by default. Design and measurements:
[docs/dev/host-backend.md](../dev/host-backend.md).

### One CUDA toolkit lookup

Every route that runs `nvcc` or links against the toolkit's libraries
finds it through `woof.cuda_toolkit`: `PATH`, then `$CUDA_HOME/bin`,
`$CUDA_PATH/bin`, `/usr/local/cuda/bin` and `/opt/cuda/bin`, with an
error that lists every place it tried. This covers the samf analytical
adjoint, the MYNN 4.7.1/4.8.0 builds, the surge device build, the HIP
compiler identity and the HIP-on-NVIDIA Rust driver build (`hip_rust`).
So the driver links the same toolkit the identity names. `CUDA_PATH` no
longer outranks an nvcc on `PATH` there.
`WOOF_HIP_NVIDIA_CUDA_PATH` still pins the driver's toolkit.

### Free-threaded Pixi environments

The model environments (`default`,
`cuda12`, `mlx`, `cpu`) run on conda-forge's free-threaded CPython 3.14t
and set `PYTHON_GIL=0`. Their standard-CPython twins are `default-gil`,
`cuda12-gil`, `mlx-gil` and `cpu-gil`, which lock the same package
versions. Every dependency resolves to a cp314t build, and nothing is left
out: `wrf-rust` has no cp314t wheel and builds from its sdist with the
environment's Rust. The Metal launcher (`woof.backend.metal.ext`) declares
free-threading support, and importing `woof` leaves the GIL off even
without `PYTHON_GIL`. Importing netCDF4, cftime, numcodecs (and so xarray
and zarr), icechunk, rapidgzip or google-crc32c would switch it back on,
which is why the environments set it. Details:
[docs/install.md](../install.md), "Free-threaded Pixi environments".

### Performance work

Metal: out-of-line compilation of the largest units,
compile prefetch and persisted translations, fewer host syncs per step,
and hardware fast paths that keep the same words (a strict 3 km forecast
went from 47.7 to 42.1 s per forecast hour); CUDA: a memory-capped compile
pool and fewer boundary launches. The sixth-order filter of every
mass-point row (theta, moisture, chem, TKE) is one launch per step
(`diff6_multi`, byte-identical: CUDA Haleakala 333 m LES about 9 % less
wall per forecast hour, Edinburgh 3 km about 2 %; `WOOF_DIFF6_MULTI=0`
restores the per-field launches). Advection folds each species' tendency
zero-fill into its first accumulating launch (`zero_first`, word-identical
on CUDA and Metal). On CUDA the four flux-divergence launches take 32 x 4
thread blocks instead of 128-wide rows (word-identical; 6-14 % less kernel
time at 150-260 points per row on the A6000; Metal keeps the rows). The
positive-definite flux and renormalisation launches take 64 x 4 blocks
on CUDA (word-identical in fast and strict; 3-11 % less kernel time,
e.g. 257 -> 230 us at 50x150x186; `WOOF_PD_BLOCK=BXxBY` overrides, width
a multiple of 32; Metal keeps the rows). Its advection receipts for the 32 GB and 96 GB sm_120
(Blackwell) cards are **not re-pinned**: no Blackwell card was available, so
`certified_unrepinned` in each fixture's `gpu-receipts.json` records the
pins and the commit, and the gate warns rather than fails for those pins.
They are marked stale pending a re-record on a 32 GB sm_120 card; until then the
48 GB sm_86 receipt stands in and gates kernel edits (`certified_stand_in`). An RK stage's lateral specified/relaxation
rows (u, v, theta, phi, w, mu) are one launch that also absorbs their held
zero-fills and interior ufuncs (`state_relaxation_multi`, byte-identical;
about 33 launches, 15 memsets and 15 strided adds fewer per nested domain
step on the LES, 34 launches fewer per step on a 3 km specified domain;
`WOOF_LBC_RELAX_MULTI=0` restores the per-row launches). The launch walks
each level's frame rings first and the interior after, so the relaxation
runs in dense warps (word-identical; 243 -> 145 us per nested-stage
launch at 49x120x150, 479 -> 121 us at 49x120x120; CUPTI kernel time on
a shared A6000, default numerics, against the merge base). The step-end
`spec_bdy_final` takes its forced fields (u, v, theta, phi, moist scalars,
w on a nest) in one table-driven launch while every field has at most 1M
cells (`finalize_state_multi`; each cell runs the per-field kernel's own
body, byte-identical in fast, strict and WRF-exact on CUDA and Metal;
10 fields at 50 levels, CUDA-event minimum on a shared A6000: 73 -> 46 us
at 60x60, 160 -> 138 us at 100x120; larger domains keep the per-field
launches, which are faster there; `WOOF_LBC_FINAL_MULTI=0` restores them,
`WOOF_LBC_FINAL_MULTI_MAX_CELLS` moves the cut). WRF-Solar's
FARMS surface irradiance (`swint_opt = 2`) is one launch per step: the
column kernel composes the cloud fraction per cell, merges the MYNN
boundary-layer cloud, scales the microphysics radii and writes the six
fluxes and the published cloud fraction itself (byte-identical; about 20
launches and copies fewer per step; `WOOF_FARMS_FUSED=0` restores the
per-step glue; cloud options outside the shared composition keep it).
The Smagorinsky scalar rows (theta, moisture, chem, TKE) take their
horizontal flux and divergence launches four rows at a time with the face
and cell metrics formed once (`wrf_smag_flux_s_multi`/`wrf_smag_hd_s_multi`,
byte-identical; `WOOF_SMAG_MULTI=0` restores one launch pair per row).
A one-card resident forecast that does not fit its card at four rows, even
at the narrowest MYNN width, takes three, two or one, and if one row does
not fit either, stops storing the u and v stress coefficients
(`smag_cm`/`smag_c12`). Each rung frees about 0.71 GiB at 1797x1057x50, the
words are the same, and preflight, `woof go`, `woof check` and the run door
choose the rung through one function; the run prints it. Forecasts that fit
keep four rows and the stored coefficients, and `WOOF_SMAG_UV_FACES`, set
either way, wins.
Cost per pass, measured on an RTX A6000 at 600x420x50: nine scalar rows
take 19.1 ms at four rows, 19.3 at three, 24.1 at two and 34.1 at one; the
u and v stresses take 6.8 ms with stored coefficients and 26.2 without.
Scaled to 1797x1057x50 against a 1.70 s step (an estimate, not measured on
a 96 GB card) that is about 2% of a step at two rows, 7% at one and 15% at
one row without the coefficients. A nest tree, several cards and the
prepared-tree doors (met_em, WRF input) do not go down the ladder.
The prices are estimates from the itemized arrays, not measurements at this
size, and their error at 96 GB is unknown: full HRRR is admitted 0.05 to
0.10 GiB under 94.47 GiB free. A forecast that does not fit at any rung is
refused before anything is allocated, naming `[tiles] mode = 'auto'`. If an
admitted run still runs out of card memory, `WOOF_SMAG_UV_FACES=0` frees the
stored coefficients (0.71 GiB at 1797x1057x50, stresses 6.8 ms to 26.2 ms a
pass in the measurement above).
Their vertical diffusion takes up to eight rows per launch with the
K and density averages and rdz formed once (`wrf_smag_vd_s_multi`,
byte-identical; `WOOF_SMAG_VD_MULTI=0` restores one launch per row).
The u and v Smagorinsky stress divergences read the stress coefficients
(rho K, rhoavg kavg) stored once per step (`smag2d_uv_faces`,
byte-identical in fast and strict numerics) where each point re-evaluated
up to ten of them: the u+v pair 1.3 -> 0.44 ms at 49x120x150 and
9.5 -> 2.1 ms at 49x300x300 on an A6000, 4.0 -> 2.0 ms and 32 -> 18 ms on
an M3 Max (`WOOF_SMAG_UV_FACES=0` restores the per-point kernels).
`km_opt = 2`'s TKE source reads the defor13/defor23 faces stored once
(`smag2d_tke_faces`, the `wrf_tke_rhs` statements on the stored words,
byte-identical in fast and strict numerics) where each mass point
re-evaluated up to six of them (`WOOF_TKE_FACES=0` restores the
per-point kernel). The w stress divergence runs upstream's face route
(`smag2d_wfaces`: each face's deformation stored once, where the per-point
`wrf_smag_hd_w` re-evaluated it up to twelve times) by default. The words
are the per-point kernel's in fast and strict numerics and over two real
3 km forecasts (`GPUWM_SMAG_W_STRESS_CACHE=0` restores that kernel). On the
10 m urban LES suite (152x160x124, A6000) the step is 104.6 ms with the
per-point kernel and 90.8 ms with the faces.
`WOOF_ACOUSTIC_KPAR=1` takes a level-parallel w''-phi'' solve (32 columns
x 8 lanes per block; 1.7-2.2x the column kernel's speed per launch on an
A6000): opt-in, because on CUDA its words are the column kernel's generic
build's, not the shape-specialized build's that runs by default. Past 192
levels the column kernel runs instead, which `woof check` and the run log say,
and past 256 the switch is refused by name: the kernel would need more shared memory than CUDA allows. The
column w''-phi'' solve itself takes its forward sweep in the forcing loop
and its back substitution, damper, phi'' update and p''/alpha''
diagnosis in one top-down pass (byte-identical in fast and strict
numerics on CUDA and Metal): 725 -> 655 us per launch at 49x228x276 and
367 -> 329 us at 49x150x186 on an A6000 (CUPTI kernel time per launch,
default numerics and shape-specialized build, this change against its
merge base, on a shared GPU; output words compared equal). The specified/nested frame's
phi'', w'' and p'' update launches over the ring's columns with level
lanes instead of one thread per column of the domain
(`advance_frame_phi_w_ring`, byte-identical in fast and strict
numerics): 108 -> 25 us per substep at 49x150x186 and 116 -> 33 us at a
nested 49x228x276 on an A6000 under the same conditions. On Metal the
YSU boundary layer launches 64 column blocks per GPU core per tile
(workspace capped at 512 MiB), so on a 40-core M3 Max a 228 x 276
domain is one launch instead of four (byte-identical in fast,
strict and WRF-exact numerics; Alps 3-1 km on an M3 Max: `ysu_column`
46 -> 32 ms of isolated GPU time per d01 step, 10 -> 3 launches;
`WOOF_METAL_YSU_TILE_BLOCKS=16` restores CUDA's width, and CUDA keeps
its occupancy-bounded 16 per SM). On Metal the Smagorinsky deformation
reads u/msfu and v/msfv stored once per face instead of dividing at
every stencil point, in every K launcher (km_opt 1, 2, 3, 4 and 5;
9-11 % off the 2-D launch, TKE K 15.5 -> 14.4 ms and 3-D Smagorinsky K
23.0 -> 21.9 ms at 49x228x276 on an M3 Max, the same words;
`WOOF_SMAG_DEFORM_HAT=0` restores the old kernel; CUDA keeps it,
because the extra pass did not pay there). MRF, New SAS and the
registry column cumulus (BMJ and its siblings) take the same Metal tile
rule as YSU, 2,048 columns per core under the byte cap (byte-identical
in every numerics mode; 49x228x276 on an M3 Max: MRF 8.4 -> 6.5 ms,
New SAS 54.6 -> 33.1 ms per launch, BMJ 16.3 -> 12.5 ms on 63k
columns, EEPS 14.4 -> 11.6 ms at 49 levels;
`WOOF_METAL_COLUMN_TILE_BLOCKS` sets the width in 32-column units;
CUDA keeps its occupancy-bounded tiles). Hex: CUDA
subcycle graphs stay on under the adaptive time step, one graph per
repeated step length. On a 4,565-cell variable-resolution mesh, a
byte-identical adaptive run takes 0.47-0.64x the eager adaptive time and
0.38-0.47x the fixed-step time (`WOOF_HEX_CUDA_GRAPHS_ADAPTIVE=0` restores
the eager path). Hex on Metal: the regional garbage-column scrub passes
its descriptors by value (`WOOF_HEX_SCRUB_WORDS=0` restores the device
table), and a fresh storage's address waits only for its scheduling
(`WOOF_METAL_ADDRESS_ASYNC=0` restores the eval). Together they remove
about 96 % of the queue drains on that mesh, and the hour takes 0.59x the
wall time on edi-vr and 0.64x on a uniform 12 km mesh. Both are
byte-identical. Hex on CUDA: a forecast keeps its kernel images in the
box's kernel cache (`<kernel cache root>/cupy`) instead of each run's
`--scratch`, so a regional run in a fresh work dir no longer recompiles
in its first step (edi-vr 1 h on an A6000: step 1 from 42.5 s to 3.6 s,
byte-identical; `WOOF_HEX_SHARED_KERNEL_IMAGES=0` restores the per-run
cache). A CUDA process reads a decompressed copy of each `.xz` kernel
pack kept under `<CUPY_CACHE_DIR>/gpuwm-kernel-packs-decoded` instead of
decompressing it again (pack load 5.7 s to 1.8 s per process on pb).
Hex regional scalar transport reads each edge's advection stencil once
per (edge, level chunk) and walks the tracers
(`transport_edge_values_regional_hoist_v841`, byte-identical in fast and
strict numerics on CUDA and Metal; Alps 3 km variable-resolution, 11
tracers: 28 -> 2-3 ms per launch on an M3 Max, 15 -> 0.55 ms on an A6000;
upstream 1.2.0's kernel since the sync; `WOOF_HEX_REGIONAL_TRANSPORT_HOIST=0`
restores the element kernel).
Hex regional forecasts keep each LBC interval's expanded driving
tendencies for the whole interval (up to 256 MiB per rank;
`WOOF_HEX_LBC_TEND_CACHE_MB` sets the cap, 0 expands on every call), and
MPAS physics producers that write a whole resident pool field write it in
place instead of copying through a private buffer
(`WOOF_HEX_POOL_DIRECT=0` restores the copy). Both are byte-identical in
fast and strict numerics on CUDA and Metal (Alps VR 1 h: Metal median
step 241 ms against 245-294 ms off).
Hex MYNN on Metal gives every column its own worker (within the
one-eighth-of-free-memory bound) instead of 128 per GPU core, so the
column loop no longer strides: on the 14,751-cell Alps VR mesh
`mynn_mmm_run` drops from 112 to 50 ms a step, byte-identical
(`WOOF_HEX_MYNN_WORKERS_PER_PROCESSOR` sets the per-processor cap on
either backend; CUDA keeps 128 per SM).
Hex `woof hex moving`: the resident forecast process prepares the next
region beside the running one only when the host has room for a second
copy (`WOOF_HEX_MOVING_PREPARE_HOST_GATE=0` always prepares;
`WOOF_HEX_MOVING_PREPARE_HOST_RESERVE_GB`, default 2, is the room kept
free; the copy is priced at the last preparation's peak growth times
`WOOF_HEX_MOVING_PREPARE_HOST_MARGIN`, default 1.25), and on Linux it gives the freed heap back at each move. A skipped
preparation makes the move slower; the words are the same.
Hex `woof hex moving` corridors: an opt-in acute seam finish
(`"seam_finish": "acute"` in the case's `mesh.corridor` block). Frame and
template are built with `--geometry 2 --field steps` (version 1's stepped
rings, geometry 2's finishing relaxation). The stitch then closes the two
angles facing every seam edge whose dvEdge/dcEdge is under 0.08, moving
seam generators only. On the moving48 corridor (members 0, 180 and 540 km
along the track) the members' minimum dvEdge/dcEdge rises from 0.040 to
0.065, and from 0.040 to 0.080 at the seam. Edges under 0.1 fall from
882-915 to 62-67. The atmosphere del4 stiffness (dt nu4 lambda_max) falls
from 0.36 to 0.28. The default is unchanged: a corridor without the word
is built as before (the same centres, byte for byte), and geometry 2
without it is still refused. A stale geometry-1 frame or template is
refused under the word. `woof hex moving check --family corridor
[--seam-finish acute]` runs the jolt check on a reduced corridor (about
13,600 cells) stitched the same way. There, with the finish, the balanced
move's worst jolt is 1.02 (1.05 without it; the limit is 1.5), and mass,
theta and tracer change by at most 1.3e-12.
The Metal facade's `get(out=)` reads the evaluated buffer in
place from unified memory and copies once, into `out`: the history
writers' per-field staging into page-locked blocks takes about half the
time (40 Edinburgh 3 km fields: 51-86 ms against 111-143 ms median,
byte-identical; `WOOF_METAL_DIRECT_OUT=0` restores the two copies).
WRF on Metal: the Smagorinsky row kernels' by-value address
tables beside their grid pointers, and the spec-zone ring copy's device
table, are resolved to the buffers they name and ordered by MLX instead
of a queue drain before and after each launch (Edinburgh 3 km: 26.5 to
10.8 blocking drains per step, byte-identical;
`WOOF_METAL_RESOLVE_DEVICE_TABLES=0` restores the drains). Hex on Metal:
the solve-region checks, the physics seam's per-species tables and the
MPAS sea-ice driver tables are resolved the same way (Edinburgh 3 km
variable-resolution: 23 to 0 drains around those launches per step,
byte-identical). A host upload (`cp.asarray`) is held as the array
built from host memory, not as a lazy contiguous copy, so reading a
freshly uploaded table no longer waits for the GPU queue (hex Edinburgh
3 km variable-resolution: the WSM6 recovery table's read from 14 to
0.1 ms per step, byte-identical; `WOOF_METAL_READY_UPLOADS=0` restores
the old path).
A device-to-device `copy_from_device(_async)` between facade arrays (the
wrfout writer's per-field snapshot) is one ordered device copy instead of
a read back and a write: the writer's host time per Edinburgh 3 km frame
falls from 761-1061 ms to 470-576 ms, byte-identical
(`WOOF_METAL_DEVICE_COPY=0` restores the host round trip).
Metal: woof's glibc binary32 `logf`, `expf` and `powf` ports
(`gfk_log`, `gfk_exp`, `gfk_pow`) compute in binary64, which Metal
emulates in integer arithmetic. They now first evaluate the same
formula in float pairs and keep that word only when no binary32 rounding
boundary lies within its error bound, and otherwise run the binary64
body. The words are identical by construction, and every binary32
input (logf, expf, and powf at 20 exponents) plus 2^30 random powf
pairs was checked under both subnormal modes
(`tools/metal_gfk_fast_grade.py`). The surface-layer kernel
`sfclayrev` is 5.5x faster (55x83: 11.70 to 2.14 ms). On the hex
Edinburgh 3 km variable-resolution forecast, WSM6 drops from 22.5 to
5.2 ms per step, the surface layer from 21.0 to 6.6 ms and Grell-Freitas
from 8.3 to 4.6 ms; one forecast hour integrates in 44-47 s instead of
50-57 s, with byte-identical history.
`WOOF_METAL_GFK_FAST=0` restores the binary64-only path.
MYNN's own copies of the same routines (`mynn_libm.cuh`, used by the MYNN
surface layer, the MYNN PBL and k-epsilon) now take the same shortcuts.
They are graded with `tools/metal_gfk_fast_grade.py --family mynn`, and
their words are identical with the shortcut on and off. The MYNN surface
layer on Metal (24,320 columns) drops from 3.6 to 2.0 ms (wrf_461) and
from 3.3 to 2.2 ms (gsl_wrf39).
The Metal facade's `ReductionKernel` folded each output on one thread.
An exact, order-free and idempotent fold (`a | b`, `a || b`, `a & b`,
`a && b`, a concrete reduce type and an `out = a` post-map) over 4096
or more elements per output, with fewer than 2048 outputs, is now folded
in slices and then across the slices, giving the same value (hex Edinburgh 3 km
variable-resolution: Noah-MP's surface identity check from 3.6 ms to
0.16 ms per step and the transport species-word check from 1.4 ms to
0.18 ms, byte-identical; `WOOF_METAL_SPLIT_REDUCTIONS=0` restores the
serial fold).
The Metal facade's binary64 glue now runs on the GPU instead of on a host
copy, with NumPy's words (a NaN only has to be a NaN): `where`, narrowing
`astype` (to float32 with subnormals kept, bool and the integers),
`abs`/`floor`/`ceil`/`trunc`/`rint`/`sign`, `maximum`/`minimum`/`fmax`/`fmin`,
the predicates, `max`/`min`/`nanmax`/`nanmin`/`any`/`all` over any axes,
`sum`/`mean` over the axes of a C-contiguous array, `argmax`/`argmin`,
`nonzero` and boolean-mask indexing, `take`, binary64 `add.at`/`scatter_add`
(NumPy's order for a repeated index), `cumsum`, `searchsorted`, stable
`argsort` and integer `sort` (`woof/backend/facade/_f64words.py`,
`_indexglue.py`). In the component tests that use them (hex stochastic
physics, LETKF, MALI, MICM, nudging) the facade's host fallbacks drop from
14,490 calls (890 ms) to 2,075 (145 ms). What stays on the host: the
transcendentals and `matmul` (fast mode runs them on the GPU, see the next
paragraphs), a default-kind float `argsort`/`sort` in exact mode (its ties
are not defined), and a
binary64 running sum over a few long lines (`cumsum`, an axis-0 `sum`),
which the host's NumPy runs faster than one GPU thread per line.
`WOOF_METAL_F64_HOST=1` keeps all binary64 glue on the host.
Fast mode (the default) runs the binary64 transcendentals on the Metal GPU
(`exp`, `expm1`, `log`, `log2`, `log10`, `log1p`, `sin`, `cos`, `tan`,
`arcsin`, `arccos`, `arctan`, `arctan2`, `sinh`, `cosh`, `tanh`, `hypot`,
`power`), as the df64 libm kernels instead of NumPy's host `libm`. This
changes the words: the result is within about 1e-14 relative of NumPy's
(measured at 1M points: `exp` 7.6e-15, `sin` 1.1e-14, `tanh` 2.1e-14,
`arctan2` 1.2e-14, `power` 7.7e-14; `arcsin` 2.2e-16). Time per call at 1M
points, host to GPU: `exp` 16.6 to 2.05 ms, `sin` 21.6 to 1.6 ms, `arctan2`
63 to 0.8 ms, `power` 17.3 to 0.73 ms, and nothing is uploaded. In the
consumers: the LETKF great-circle distance for 2M pairs 147 to 60 ms (max
relative difference 3.3e-13, a composite of several calls), the hex
stochastic-physics `exp` over 4M points 32 to 3.2 ms (9e-15), MICM
`cos_sza` over 40,962 cells 13.8 to 7.2 ms (3e-10 relative, at values near
the terminator where cos(sza) is near zero). Exact mode
(`--physics-mode exact`, or a WRF config that resolves to exact; either
sets `WOOF_PHYSICS_EXACT=1` for the process, and a later correct-mode run in
the same process clears it) and strict numerics
(`GPUWM_NUMERICS=strict`, `WOOF_HEX_NUMERICS=strict`) keep NumPy's host
words, as does `WOOF_METAL_F64_HOST=1`.
Fast mode also runs float `matmul`, `@` and 1-D/2-D `dot` on the Metal GPU
(`woof.backend.facade._matmul`): one thread per output element, a fused
multiply-add per contracted index in index order (the fixed-order `bgemm`),
so the words are the same on every run and differ from the host BLAS's by
rounding (max error relative to sum |a_i b_i|, about 1e-15 per contracted
element in binary64, 1e-6 in binary32). Time on an M3 Max, host to GPU: the
RdaEnsembleB ensemble square-root products (binary32) 27 to 4.3 ms, the
LETKF `C Yb` batch (5520 of 10x200x10, binary64) 68 to 14 ms. Large
binary64 products are the exception, because the host BLAS beats a
thread-per-output kernel: a single product at 64^3 multiply-adds or more
(`HOST_F64_SINGLE_MNK`, 512^3 took 2.4 ms on the host and 16 ms on the GPU)
and a batch whose matrices have 2M or more each (`HOST_F64_BATCH_ITEM_MNK`) run on
the host BLAS, with its words. Binary32 products of any size stay on the GPU.
Exact mode and strict numerics keep the host BLAS for every product.
Fast mode also runs the default-kind float `argsort` and `sort` (binary32
and binary64) on the Metal GPU as the stable order
(`woof.backend.facade._indexglue`), instead of NumPy's quicksort on the host.
Where keys tie (equal values, -0 against +0, NaNs) the stable order keeps the
index order, which NumPy's quicksort does not promise (NumPy's own `sort`
gives different bytes for -0/+0 ties on repeated calls of one array), so an
index, the sign of a zero or a NaN payload can differ; the sorted values are
equal (maximum relative difference 0) and every run gives the same result.
Time on an M3 Max, host to GPU: `argsort` of 2M binary64 368 to 24 ms (216 to
77 ms on a loaded machine), `sort` 140 to 44 ms (59 to 41 ms),
`argsort` of 2000x1000 binary32 along the last axis 186 to 3 ms. Exact mode
and strict numerics keep NumPy's host sort.
`WOOF_METAL_GPU_TIMES` times each kernel. Its per-launch command
buffers also hold the lazy MLX work the launch waited on, and their GPU
intervals overlap, so a facade write (`woof_copy_4`) used to carry other
work's time (on the Alps 3 km/1 km pair, 883 of 2047 timed ms per step).
`WOOF_METAL_GPU_TIMES_ISOLATE=1` is a profiling mode with the same words:
each launch runs alone, after its lazy inputs are evaluated and counted
apart, and writes are keyed by their Python call site. There the facade's
writes cost 45 ms of 1357 per step (Alps hex variable-resolution mesh:
65 of 667 ms, where `mynn_mmm_run` is the top kernel at 107 ms).
The open-boundary frame zero and copy (`zero_frame`, `copy_frame`)
launch one thread per frame element instead of one per buffer element,
storing the same words (Alps 1 km nest: about 13x faster on Metal and 7x
less kernel time on CUDA).
Firebrand spotting (`fs_firebrand_gen_lim > 0`) picks its release cells in
parallel. The source's selection ran on one GPU thread with a rank search
quadratic in the burning cells; it now uses integer counts, a device sort
for the ranks and an index-ordered scan for the emission, with the same
words (a 360 x 360 fine fire grid: 3.86 to 0.011 s per generation on an
A6000, 27.2 to 0.012 s on an M3 Max; a 1000 x 1000 grid takes 0.03 s,
where the old selection had not finished one generation after 28 minutes).
Inserting the new firebrands into the particle arrays
(`sfire_spotting_generate`, also one GPU thread over the whole capacity)
is parallel too: a count, a check, a write and a consume kernel give the
serial insert's particles, identifiers and counters word for word; a
refused insert still raises at the insert.
Compacting the particle arrays and folding the landings into the history
fields (area, burn mask, risk, likelihood) also ran on one GPU thread;
they now run on parallel launches with the serial kernels' words. A
138 x 138 x 60 fire case with firebrands steps in 22.6 to 24.4 ms instead
of 31.2 to 32.4 ms on an A6000 (four interleaved pairs, same output words).
`woof fire-ideal` now fills the landing risk and likelihood
(`FS_FUEL_SPOTTING_RISK`, `FS_SPOTTING_LKHD`) at each history time, as
`woof run` does; they stayed zero before. The fields that belong to them
change too: `FS_COUNT_LANDED_HIST` and `FS_GEN_INST` start again after each
frame, and `FS_FRAC_LANDED`, `FS_LANDING_MASK`, `FS_FIRE_AREA` and
`FS_COUNT_RESET` are set. All other fields, and runs without spotting, keep
their words.
`woof.radtran`'s two-stream solver can opt in to an energy-conserving
Lambert surface (`twostream_lambert flux`). By default it keeps libRadtran
twostr's surface condition, which reflects 2/sqrt(3)*A*F; the opt-in reflects
A*F. The solver's conservative-scattering accuracy limit (`RT_DITHER`) is
documented in docs/dev/radtran.md.
`woof.radtran.driver.compute` also takes an opt-in `parametric` aerosol
(`ParametricAerosol`: per-layer optical depth at 550 nm, Angstrom exponent,
single-scattering albedo, Henyey-Greenstein asymmetry). Default None.
The `woof.radtran` spectral diagnostic (`radtran_*`) is cheaper, keeping
the same words. `radtran_disort.cu` compiles in about 6 minutes in
0.55 GB, against over an hour in over 17 GB before: its helpers are kept
out of line on CUDA. Its workspace is interleaved across threads on CUDA,
and on CUDA its chunk is sized from free device memory. Together these
make the 16-stream solver about 9x faster on an A6000. The Hu & Stamnes cloud optics
are evaluated vectorized, with `np.interp`'s own multiply-add (fused or
not, as numpy was built). The layer optics run on host threads over
blocks of columns. On the Alps 3 km/1 km pair, one 550 nm call fell from
about 190 s to 11 s, and a three-wavelength call from about 570 s to
28 s. With an output every 10 minutes, the hour costs 209 s instead of
2,578 s; with no diagnostic it costs 61 s. Eight wavelengths in one call
on such a domain used to hold over 13 GB of host memory. The
representative wavelengths are now solved in groups bounded by
`WOOF_RADTRAN_GROUP_BYTES` (default 2 GiB), with the same words: 6,000
columns x 8 wavelengths peak at 2.6 GB instead of 3.6 GB.
Each block of columns runs every wavelength of a group with one cache of
what does not depend on wavelength. That cache holds the layer air and
gas columns, the cloud radius selections and the REPTRAN pressure,
temperature and vmr brackets. All eight REPTRAN lookups share one grid,
so one bracket serves every species looked up without a vmr (H2O, looked
up with its vmr, takes its own vmr-interpolated bracket). The blocks write straight into
the solver's arrays, and the AFGL splice is written in place. The words
are unchanged: 30,000 columns x 8 wavelengths take 15 s instead of 23 s
on the A6000 host. Night columns are dropped before the AFGL splice,
cloud and aerosol preparation, not only before the solve, and every day
column keeps the AFGL levels of the whole set (the same words). That
saves about 0.35 s of a 4.1 s call at 100,000 columns with 30 % in
daylight (M3 Max).
The RRTMG band and g-point output (`rrtmg_spectral_output = "bands"` or
`"gpoints"`) keeps only the surface and top levels it publishes, with the
same words: a 12,000-column shortwave call with g-points fell from about
2.9 s to 0.3 s on an A6000, and with bands from about 0.5 s to 0.15 s.
Multi-scale Kain-Fritsch (`cu_physics = 11`) launches 256 columns per SM
instead of 64, so both of its resident blocks stay busy: `mskf_column`
fell from 32.5 to 11.0 ms per step on Edinburgh 3 km (A6000),
byte-identical.
Hex: the composite step's scheme health checks (microphysics, YSU,
Grell-Freitas, Noah-MP's surface identity, the lagged heating rate and
the radiative-carrier finiteness) record on the device and are read
once, just before the step commits, so a failure is still refused and
rolled back by the step that produced it (Edinburgh 3 km on Metal: 257
to 247 ms per step, byte-identical; `WOOF_HEALTH_READBACK=immediate`
restores the per-check reads).

Morrison (`mp_physics` 10 and 40): the reflectivity without the melting
term is one GPU launch on CUDA and Metal instead of a loop over levels.
CUDA and Metal's strict numerics keep the words. Metal's fast numerics
(the default there) change 3 of 7,642,018 values, by at most 2 ulp (7.5e-9
dBZ). In fast numerics a call on 49x300x300 points takes 15 ms instead of
1.35 s on a Mac and 9.6 ms instead of 137 ms on an A6000; in strict, 525 ms
instead of 1.19 s and 9.8 ms instead of 102 ms. The model's own equations do not
read it; output, storm-following nests and radar tools do.

### sm_86 kernel images for the DA lanes

The shipped kernel packs hold sm_89, sm_90, sm_100 and sm_120, so an Ampere
workstation card (sm_86: RTX A6000, RTX 3090) compiled every kernel through
NVRTC at first use: a cold RDA 4dvar spent about 283 s of its `model_build`
(302 s cold, 19 s warm) and the WRF-exact 4D-Var lanes about 30 s. A new unit
pack family, `sm86` (`woof.kernel_aot.UNIT_PACK_FAMILIES`), holds sm_86 images
for the requests those lanes record, one file per compiler
(`sm86-<compiler digest>.json.xz`) in `woof/data/kernel-packs`, which the fork's own
wheel carries (the kernels companions are the engine's, so the fork cannot add to
them; the two packs are 5.8 MB against 10.7 MB of room under PyPI's 100 MB file
limit). It is the same
NVRTC compile of the same source with the same options, bound by the same
identity, source, option, header-tree and image checks as every other pack, so
output is byte-identical to the JIT build; a request it lacks compiles as
before. `ARCHITECTURES` is unchanged (the other packs are not rebuilt); the
loader also accepts `EXTRA_ARCHITECTURES = ("sm_86",)`. The hex core
(`woof.hex.cuda_backend.aot`, which RDA's model build compiles through: 244 of
its 322 cold seconds) has its own pack loader, so it has its own supplement,
`sm86hex-<compiler digest>.json.xz` (301 images, 4.6 MB; the other is 107
images, 1.2 MB). Both are for NVRTC 13.4.92 (`gpu-cu13`) only; other compilers
compile as before. A kernel source edit leaves its image unbound (it compiles
through NVRTC) until the pack is re-recorded. Opt-in sources
(`cuda_powf`) are never put in it, so it carries no NVIDIA-derived or LGPL
code. Re-record when a kernel the lanes use changes:
`tools/record_sm86_requests.sh OUT COMMAND...` on a card in the exact
CuPy/NVRTC environment, then `tools/build_sm86_pack.py --recordings OUT/rec-*.json` and
`--hex --recordings OUT/hex-*.json` (CPU workers; cap them on a shared host).

### Continuous integration and releases

GitHub Actions on Linux and
macOS, with a self-hosted CUDA job. Hosted runners skip a few heavyweight
tests by name, and main's full run is periodic. Every merge to `main`
tags and writes release notes; PyPI gets the newest `metal-woof` tag once a day
([docs/dev/ci.md](../dev/ci.md)).

## Corrections, exact mode and determinism

### Which repairs a run takes

Upstream WOOF 1.2.12 added about 70 repairs of WRF's and MPAS's physics, starts
and boundaries, and switches most of them by the numerics mode alone. In this
fork the physics mode decides first:

| Physics mode | Numerics | Upstream's repairs | The fork's correction keys |
|---|---|---|---|
| correct (default) | fast (default) | on | on |
| correct | strict | off: the original words, as upstream has it | on |
| exact | fast or strict | off | off |

The mode covers the preparation as well as the forecast. An exact forecast
refuses a start made in correct mode and prints the command that remakes it
(`woof hex init --physics-mode exact` on the hex route). A resumed run says
which corrections differ from the ones its checkpoint was written with.

### Corrections of WRF/MPAS quirks, on by default (correct mode)

Each key changes only the arithmetic it names, where its scheme runs.
Exact mode turns every one off, so the run is the WRF 4.7.1 / MPAS v8.4.2
oracle word for word (BouLac and k-epsilon at the default
`boulac_generation = "wrf_481"` are WRF 4.8.1's words, which carry ML1's
BouLac sign); parity tests run in exact mode. Exact mode is a
strict `GPUWM_WRF_EXACT=1` process or every correct-mode key set false
(WRF route), `--physics-mode exact` (hex door), or
`config_physics_mode = 'exact'` (MPAS-Ocean, MALI and MPAS-Seaice config
dicts).
Known fault, since WOOF 1.1.0: a hex forecast with WOOF's column physics
(not the MPAS suites) keeps these corrections on under `--physics-mode exact`
alone. Set `GPUWM_WRF_EXACT=1` as well until this is fixed.
- `woof_quirk_corrections` is the umbrella. Unset (the default), the
  corrections follow the mode, and a correction's own key wins: that
  turns one off in correct mode, or on in exact mode. `"all"` / `"none"`
  turns every one on / off whatever the mode (the hex door takes
  `--quirk-corrections all|none`); a key set false next to `"all"` is
  refused by name, and a key set next to `"none"` wins. On the WRF route
  the keys are correct-mode findings FQ1-FQ13 and FQ16, so the run receipt's
  `correct_mode` block names them.
  It covers `gf_deep_rain_evaporation_booking`, `ysu_surface_heat_exner`,
  `mynn_sfclay_psih_zolzt`, `noah_smc_floor_booking`,
  `thompson_rain_snow_closure`, `rrtmg_lw_model_top`,
  `thompson_lamc_updated_rc`, `noah_land_ice_rain_runoff`,
  `noah_snow_series_conductivity`, `mynn_sfclay_q2_land_cap`,
  `kf_capped_downdraft_rain_floor`, `diff_metrics_seam_slope`,
  `pd_adv_west_courant`, `eps_deng_w_factor`,
  `rhs_ph_specified_x_fourth`, `afwa_ptype_cloud_top_intent`,
  `rrtm_lw_cold_cloud_ice`, `diff_6th_rate_per_second`,
  `wdm7_rain_fall_conserves_water`, `nest_keeps_parent_ice`,
  `bioemi_ket_added_once`, `noahmp_dvic_defined_start`,
  `noahmp_dvic_capacity_base_floor`, `noahmp_dvic_i0_moisture_floor`,
  `thompson_warm_rime_to_rain`,
  `gf_thin_layer_downdraft`,
  `temf_calm_exchange_floor`, `morrison_aero_vapour_limit`,
  `eclipse_dims_every_shortwave`, `kf_convective_snow_ratio` and
  `shinhong_bep_rural_drag` (WRF route);
  `--undriven-species-boundary wrf-flow-dependent` (hex, regional, where its drivers carry it; the only
  flag `--quirk-corrections` sets); `woof_land_ice_isomip_freezing_salinity`,
  `woof_bottom_drag_dry_edges`, `woof_rayleigh_bottom_friction` and
  `woof_redi_k33`, `woof_kpp_surface_flux_time_level`, `woof_exponential_decay`, `woof_ideal_age_mask` and
  `woof_del4_tensor_viscosity`, `woof_land_ice_hj_transfer_velocity` and
  `woof_land_ice_hj99_advdiff`, `woof_global_stats_land_ice_area`, `woof_layer_volume_max`,
  `woof_surface_velocity_edges`, `woof_mld_density_gradient_fallback`,
  `woof_mld_quadratic_endpoints`, `woof_time_series_stats_first_window`,
  `woof_time_series_stats_duration_truncation`,
  `woof_time_series_stats_reset_xtime_end` and `woof_e3sm_outside_columns` (MPAS-Ocean);
  `woof_e3sm_framework_constants`, `woof_e3sm_ri_unset_levels`,
  `woof_e3sm_vmix_bottom_interface`, `woof_e3sm_eddy_mld_reference`,
  `woof_e3sm_ab2_filtered_thickness`, `woof_e3sm_redi_short_edges`,
  `woof_e3sm_redi_one_level_edges`, `woof_e3sm_frazil_skipped_columns`, `woof_e3sm_frazil_melt_heat`,
  `woof_e3sm_tidal_reference_day`,
  `woof_e3sm_tidal_ssh`, `woof_e3sm_tidal_source_tracers`, `woof_e3sm_wave_drag_depth`,
  `woof_e3sm_pp_background`, `woof_e3sm_langmuir_calm`,
  `woof_e3sm_gotm_redi`, `woof_e3sm_gotm_surface`, `woof_e3sm_gotm_length`,
  `woof_e3sm_gotm_length_search` and `woof_e3sm_filter_btr_tend` (E3SM v3.2.0 ocean); `woof_sgh_init_mask`, `woof_enthalpy_advection_units`,
  `woof_simple_velocity_bed`, `woof_statistics_extrema` and
  `woof_analysis_empty` (MALI); the MPAS-Seaice column's
  `set_sfcflux_order`, `ice_velocity_at_cell`,
  `ccsm3_absorbed_solar_layers`, `dedd_zero_volume_ice`,
  `zbgc_c2n_proteins`, `bgc_inactive_diagnostics`, `zsal_solve`,
  `bgc_snow_new_category`, `subcycle_snow_ice_tracers`, `zap_snow_area`,
  `zaero_snow_scavenging`, `shortwave_bio_grid`, `total_chlorophyll`,
  `shortwave_category_stop`, `lateral_melt_heat` and
  `algae_without_nitrate`;
  and the MPAS-Seaice velocity solver's `planar_metric_terms`,
  `periodic_local_coords` and `weak_ridge_delta`.
  The list and its values are in
  [CONFIGURATION.md](CONFIGURATION.md) and
  `woof/quirk_corrections.py`.
- `ysu_surface_heat_exner` (YSU, `bl_pbl_physics = 1`, WRF route). WRF's YSU adds the surface sensible heat flux to
  potential temperature as if it were a temperature flux and converts
  back with pi, so the column gets `HFX*pi` instead of `HFX`. That loses
  4.5% of the surface heating at 850 hPa and 14% at 600 hPa. The option
  uses `HFX/pi(1)` (not read with BEP/BEM, where YSU takes the urban
  heat sources instead; the receipt lists it as uncorrected there). Checked by the column heat budget, not yet scored
  against observations. The hex MPAS-suite YSU carries it as finding FQ2
  (see "WRF-route findings on the MPAS suite route" below).
- `mynn_sfclay_psih_zolzt` (MYNN surface layer, `sf_sfclay_physics = 5`,
  WRF route). WRF integrates the 2 m and 10 m heat profile from `z0/L`
  while its log term and the first-level `psih` start at the thermal
  roughness `zt/L`. The option uses `zt/L` throughout. It moves only the
  T2/Q2 diagnostics; checked against the corrected CPU reference, not yet
  scored against observations.
- `noah_smc_floor_booking` (Noah, `sf_surface_physics = 2`, WRF route).
  WRF's Noah raises a soil layer that dries below 0.02 to 0.02 and books
  the water it adds nowhere, so dry sandy columns gain water (up to 30 mm
  in a step on a column that starts below the floor). The option takes it
  from the layer below, and past the bottom layer from the drainage, so
  the column water budget closes. Not read with a WRF-Hydro coupling. Not
  yet scored against observations. The hex MPAS-suite Noah carries it as
  finding FQ4 (not in its WRF_HYDRO build).
- `thompson_rain_snow_closure` (Thompson, `mp_physics = 8, 28, 38`, WRF
  route). Below 0 C, WRF's Thompson limits the rain and snow losses of
  rain-snow collection but keeps the graupel gain at its unlimited value,
  so the exchange creates graupel (and its freezing heat) when rain or
  snow runs out. The correction makes the gain equal what rain and snow
  lose, floored at zero (finding FQ5). Not yet scored against observations. The hex
  MPAS-suite Thompson carries it (FQ5); RCON (`mp_physics = 29`) does not.
- `rrtmg_lw_model_top` (legacy RRTMG longwave, `ra_lw_physics = 4` with
  `ra_rrtmg_variant = "rrtmg_legacy"`, WRF route). WRF's RRTMG longwave
  matches its standard profile to the column in a loop that starts one
  interface too low, so it overwrites the model-top interface temperature
  and the top layer's with the profile and anchors at the interface below
  the top. The option keeps both and anchors at the top interface (finding
  FQ6). Not read by RTE+RRTMGP; not yet scored against observations.
- `thompson_lamc_updated_rc` (aerosol-aware Thompson, `mp_physics = 28,
  38`, WRF route). After the cloud-water update WRF's number balance forms
  the cloud slope from the entry cloud mass instead of the updated mass,
  so its mean-size clamp, and the cloud number it rediagnoses, answer a
  mass the cloud no longer holds (the sources only remove cloud water, so
  the mean size is too large: a spurious clamp at 2*D0r or a missed one at
  D0c). The option forms it from the updated
  mass (finding FQ7). The classic Thompson (`mp_physics = 8`) holds a fixed
  droplet number that never leaves the call, so it does not read it; not
  yet scored against observations.
- `noah_land_ice_rain_runoff` (Noah, `sf_surface_physics = 2`, land-ice
  points, WRF route). WRF's glacial arm keeps liquid rain in `PRCPF` and
  never reads it, booking only the snowmelt as `RUNOFF1`, so rain on a
  glacier leaves the water budget unbooked. The option adds it to the
  surface runoff (finding FQ8); a WRF-Hydro coupling carries it. Not yet
  scored against observations.
- `noah_snow_series_conductivity` (Noah, `sf_surface_physics = 2`, snow-covered
  land points, WRF route). WRF's `SFLX` computes the series (harmonic)
  snow-soil conductivity `DF1H` and never reads it; the soil heat flux
  blends the arithmetic `DF1A`, which overstates the conductivity of a thin
  pack. The option blends `DF1H` (finding FQ9); a snow-free or fully
  covered point is unchanged. Not yet scored against observations.
- `mynn_sfclay_q2_land_cap` (MYNN surface layer, `sf_sfclay_physics = 5`
  at `wrf_461`, WRF route). WRF's MYNN caps its 2 m mixing ratio at 1.05
  times the lowest level at every point, water included, while the
  surface driver's cap of the same limit runs over land only. The option
  caps over land only, so Q2 over a warm sea under cooler, drier air keeps
  its surface-flux value (finding FQ10). Only Q2 moves; not yet scored
  against observations.
- `kf_capped_downdraft_rain_floor` (Kain-Fritsch eta, KF-CuP and MSKF,
  `cu_physics = 1, 10, 11`, WRF route). When the scheme caps the
  downdraft (`DDINC = TRPPT/TDER`), binary32 `TDER*DDINC` can round
  above `TRPPT`, and WRF's bare `PPTFLX = TRPPT - TDER` then publishes a
  few ulp of negative `RAINCV` for the whole `NCA` window. The option
  floors the flux at zero, the float64 answer (finding FQ11). Off, and in
  exact mode, each kernel is WRF's subtraction byte for byte.
- `diff_metrics_seam_slope` (where WRF's mixing package runs on a periodic axis,
  WRF route). WRF's `compute_diff_metrics` fills the coordinate slope at
  a periodic seam for every level but the top w level, which keeps its
  initial zero while every other column has its slope. The option fills
  the top level too, as the engine always has; off (exact mode) the seam
  is WRF's word for word (finding FQ12). Bounded axes are unchanged.
- `pd_adv_west_courant` (positive-definite moisture transport,
  `moist_adv_opt = 1`, on a specified or nested domain, WRF route). WRF's
  `advect_scalar_pd` forms the Courant number of the second-order west
  face as `(ru/mu)*dt/dx`, where every other face, the east one
  included, forms `ru*dt/dx/mu`; WRFPLUS repeats it. The two round
  differently, so in the strict build and the TL/AD a mirrored flow is
  not advected as the mirror. The
  option takes every face's order there, in the strict primal and the
  WRFPLUS PD TL/AD together; off (exact mode) the face is WRF's word for
  word (finding FQ13). The default build's face never carried WRF's
  order.
- `eps_deng_w_factor` (WRF-Solar EPS `pert_deng` with Deng's shallow
  cumulus, `shcu_physics = 5`, WRF route). WRF's
  `Add_multi_perturb_shcu_perturbations` scales w by `pert_deng_t`
  (`module_shallowcu_driver.F:724`) while the Remove reads `pert_deng_w`
  (`:760`). The option reads `pert_deng_w` in both; off (exact mode) the
  Add is WRF's (finding FQ16). The hex Deng seat follows
  `config_physics_mode`.
- `rhs_ph_specified_x_fourth` (`h_sca_adv_order = 5` or `6` on a
  specified or nested domain, WRF route). WRF's `rhs_ph` gates the x
  fourth-order pickup at `ids+2`/`ide-3` on `open_xs`/`open_xe` only
  (y's tests `open_ys .or. specified`), so a forced domain's mass
  columns 2 and `nx-3` get no x-direction geopotential advection. In a
  fast flow across a nest's west edge that seeds a 2-dz u/phi mode in the
  relaxation zone: a 10 m LES nest under a 52 m/s jet blows up at dt
  0.1 s with WRF's form and runs with the option. The option gives those
  columns y's fourth-order stencil; off (exact mode) they are WRF's word
  for word (finding FQ17).
- `afwa_ptype_cloud_top_intent` (`afwa_ptype_opt = 1`, WRF route). WRF's
  AFWA precipitation type writes its cloud-top test as
  `rh .gt. 80 .and. saturation .eqv. .false.`, which Fortran reads as
  `(rh .gt. 80 .and. saturation) .eqv. .false.`: the cloud top is
  re-taken at every level that is not a saturated continuation, so a
  cold column with a dry layer under a saturated top types as freezing
  rain. The option keeps the evident intent, rh > 80 and not already
  saturated (snow for that column); a cold precipitating column with no
  level above 80% RH has no such top and keeps WRF's literal one (before,
  its precipitation-type accumulators turned NaN for the rest of the run);
  off (exact mode) it is WRF's reading word for word (finding FQ18). The hex AFWA diagnostics on the
  MPAS v8.4.2 suite route apply the same correction under the run's
  `config_physics_mode` (`--physics-mode`): on in correct mode unless
  `--physics-correct-skip FQ18` names it, WRF's reading in exact mode.
- `rrtm_lw_cold_cloud_ice` (`ra_lw_physics = 1`, WRF route). Under a
  scheme without cloud ice (WSM3, Eta Ferrier) WRF's RRTM longwave moves
  cloud below 273.15 K out of the liquid column to radiate it as ice,
  then overwrites the ice with the zero dummy `QI3D`: cold cloud never
  reaches the longwave. The option radiates it as ice, as Dudhia's
  shortwave does; off (exact mode) it is WRF's arithmetic (finding FQ19).
  Before this, woof radiated that cold cloud as liquid in both
  radiation schemes; Dudhia's shortwave now re-phases it as WRF does.
- `wdm7_rain_fall_conserves_water` (WDM7, `mp_physics = 26` with
  `wdm7_version = "wrf_481"`, WRF route). WRF 4.8.1 caps the rain arriving
  at a level by what the level above still holds after that level was
  emptied, and loses the rest: native 4.8.1 loses 0.2% of the column's
  water at 64 levels and 0.5% at 256 in three 60 s calls, where 4.6.1
  loses none. The option hands on what the level above gave up; off
  (exact mode) it is WRF's arithmetic (finding FQ21).
- `nest_keeps_parent_ice` (a two-way Kessler nest under a Thompson parent,
  or a WSM5 nest under a parent with graupel or hail, WRF route). WRF has no
  such pair. The option leaves the parent the ice the nest cannot carry
  and holds the parent's microphysics on the columns the nest feeds back;
  off (exact mode) the nest's zero ice is written over the parent's
  (finding FQ22).
- `bioemi_ket_added_once` (WRF-Chem's simple Guenther biogenics,
  `bio_emiss_opt = 1`, WRF route and the hex `wrf_chem` block). WRF's
  `add_biogenics` adds RADM2's biogenic ketone flux in its common block
  and again in its CRIMECH-only block, whose guard RADM2 passes too. The
  option adds it once; off (exact mode) it is WRF's double add, word for
  word (finding FQ23). No other species changes.
- `kf_convective_snow_ratio` (Kain-Fritsch, `cu_physics = 1`, `10` or `11`,
  under Noah, `sf_surface_physics = 2`, WRF route). KF makes frozen
  precipitation in its updraft (`module_cu_kfeta.F:1313-1316`) and books its
  melting in the downdraft only where cloud base is below the melting level,
  `LC < ML` (`:1705-1724`); otherwise the ice reaches the ground frozen in
  KF's own heat budget, yet `PRATEC`/`RAINCV` carry it as liquid
  (`:2504-2505`) and Noah types all of `RAINBL` with the microphysics' snow
  ratio alone (`module_sf_noahdrv.F:858-866`), so a cold column's
  convective snow lands as rain. The option holds KF's frozen share with
  `PRATEC` (0 where it melts, else `PPTMLT/TRPPT`) and gives Noah
  `SR = (SR*(RAINBL - RAINCV) + f_cu*RAINCV)/RAINBL` where KF rain arrived,
  the microphysics' `SR` unchanged elsewhere; the `SR` history field stays
  the microphysics'. Off (exact mode) it is WRF's, word for word (finding
  FQ27). RUC and Noah-MP type convective precipitation by their own rules
  and do not read it; the hex MPAS Noah ignores `SR` (`FRPCPN` false), so
  no hex route carries it.
- `thompson_warm_rime_to_rain` (Thompson, `mp_physics = 8`, `28` or `38`,
  WRF route). WRF lets snow and graupel collect cloud water at every
  temperature (`module_mp_thompson.F:2403-2439`). At or above 0 C that water
  stays liquid, but WRF books it as snow and graupel with no freezing heat
  (the warm temperature tendency, `:3176-3180`, has no riming term) and
  then melts it with Lf cooling, so the melting layer is cooled by Lf times
  the collected mass with nothing to balance it. WRF's own branch for
  `dt > 120 s` (`:2836-2844`) sends that water to rain. The option takes
  that branch at every `dt`, and the hail-aware scheme's rime volume goes
  with the mass. The melt boost from the collected water's warmth
  (`:2787`) stays. Off (exact mode) it is WRF's, word for word (finding
  FQ26). RCON (`mp_physics = 29`) carries the same branch and is repaired
  by its twin: RCON's closed water charges that rime its heat of fusion, so
  the melting is balanced and default RCON results are unchanged. There the
  key switches the twin: `--physics-correct-skip FQ26` (or the key set
  false) leaves it out, as exact mode does. RCON is refused on Metal. The hex MPAS v8.4.2 suite route's Thompson (`mp_thompson`,
  `mp_thompson_aerosols`) takes the same correction under the same id.
- `noahmp_dvic_defined_start`, `noahmp_dvic_capacity_base_floor` and
  `noahmp_dvic_i0_moisture_floor` (Noah-MP's dynamic VIC surface runoff,
  `sf_surface_physics = 4` with `opt_run = 8`, WRF route; findings FQ28,
  FQ29 and FQ31). Where the inflow
  exceeds the point infiltration capacity, WRF's `DYNAMIC_VIC`
  (`module_sf_noahmplsm.F:8263` and `:8343`, Noah-MP 848f54ad) hands its
  first saturation-excess call a depth it never set, and that call picks the
  iteration. The port keeps a NaN there, which always takes the third
  iteration; the first key starts the depth at `MIN(I_MAX - I_0, DP)`, the
  value the sibling branch sets before the same call. The third iteration's
  `RR2` (`:8445`) raises `1 - (DP - R1)/(FMAX*DT)` to `BB + 1`; past the
  curve's domain the base is negative and the column's surface runoff is
  NaN. The second key floors the base at 0, the routine's own other branch
  (`:8447`). They are the Noah-MP v5.0 opt-in package's OB6 and FQ37 on the
  WRF route's v4 port. The corrected text is substituted into the
  `opt_run = 8` units only (`DVIC_TEXT_CORRECTIONS`,
  `woof/core/noahmp_kernel_sources.py`); every other option, and exact mode,
  compiles `noahmp_water_options.cuh` byte for byte. On 600,000 constructed
  columns (13 soil classes, top layers wilting to saturated, inflow 1e-7 to
  1e-2 m/s, steps of 10 s to 1 h, `opt_infdv = 1, 2, 3`), the routine gave a
  NaN runoff in 157,902 of them in exact mode, 12,213 with the first key
  alone, and none with both. Both keys reproduce gfortran 16.2 running the
  pinned routine with the same two edits word for word (1.8 million words, 0
  differ). With the keys, the columns that reached the unset depth
  infiltrate 3.6 to 4.6 % more of their inflow on average (up to 75 % in a
  column). A soil substep can leave the top layers' summed moisture
  `TOP_MOIST` below zero (a very dry column under light rain), and `I_0`
  (`:8205`, `:8233`) then raises a negative relative moisture to
  `1/(1 + BDVIC)`. The third key floors the moisture `I_0` is computed from
  at 0, the floor the routine itself puts on `TOP_MOIST` after infiltrating
  (`:8321`, `:8392`); `TOP_MOIST` itself is untouched. In the probe's 8,414
  columns where it acts, exact mode runs off all the inflow and the key
  runs off 78 % of it on average. The Noah-MP v5.0 opt-in package's FQ38 is
  the same correction.
  Exact mode gives the pinned gfortran build's words, the NaN cells
  included. Its MIN and MAX are x86 `minss`/`maxss`, which return their
  second register operand on a NaN, so the final `MIN(RUNSRF, QINSUR)` turns
  a NaN runoff into QINSUR (all the inflow runs off); and `**` is glibc's
  `powf`, which raises a negative base to an integral power (RR2's `BB + 1`
  is 2 at `BBVIC = 1.0`) instead of giving a NaN. The generated port
  reproduces both (`GFORTRAN_MINMAX_DEST` and `dvic_powf` in
  `tools/noahmp_options_wrf461_oracle/generate_dynamic_vic.py`, which reads
  the operand order of each MIN and MAX from the build's assembly). On the
  600,000-column probe (5 % of columns with a slightly negative top layer)
  exact mode differs from gfortran in 0 of 1.8 million words, where it
  differed in the 102,867 columns the port left NaN; no other word moved.
  Every other `opt_run` keeps its words (WATER slab replays at `opt_run` 1-4,
  6 and 7 and the 3/8 runoff split are unchanged).
- `gf_thin_layer_downdraft` (Grell-Freitas, `cu_physics = 3` with
  `cu_gf_version = "gfl_873b414"`, WRF route). WRF's downdraft formula
  overflows on thin layers and returns NaN: on 72 real columns, native 4.8.0
  gave NaN in 3 at 400 and 512 evenly spaced levels and in 2 at 1,024. The
  option replaces WRF's scaling constant only where that is not finite, so no
  word changes in a column WRF finishes. The new constant is not WRF's, but
  the profile is divided by its maximum afterwards: used in every column as a
  test, it moved tendencies by about 2e-5 of the column's largest value at 49
  levels and by up to 3e-4 on deep grids. In a one-hour idealised storm
  (64 x 64 x 50) with the scheme raining in about 800 to 1,100 columns, no
  output word moved. `gf_thin_layer_downdraft = false`, or exact mode,
  restores WRF's arithmetic (finding FQ33).
- `temf_calm_exchange_floor` (TEMF, `sf_sfclay_physics = 10`, WRF route). WRF
  floors the surface layer's velocity scale at 0.01 m/s only in the value it
  carries, so still air on the first step gives zero exchange coefficients and
  NaN over land, in native WRF too. The option uses the floored scale in the
  coefficients; points above the floor keep every word. A forecast with wind
  does not change: in a one-hour idealised storm (64 x 64 x 50, lowest wind
  8.1 m/s) no output word moved. `temf_calm_exchange_floor = false`, or exact
  mode, restores WRF's arithmetic (finding FQ24).
- `morrison_aero_vapour_limit` (aerosol-aware Morrison, `mp_physics = 40`, WRF
  route). In air near 160 K, WRF's ice nucleation takes more vapour than the
  cell holds: native 4.6.1 turns 5.9e-9 kg/kg into -4.05e-6 on the test
  column. The option scales nucleation and deposition to the vapour there,
  with the ice and heat they make, so nothing is created or lost. Vapour that
  arrives negative is filled from the cell's condensate where that is enough.
  All other columns keep every word. In a one-hour idealised storm
  (64 x 64 x 50) no output word moved.
  `morrison_aero_vapour_limit = false`, or exact mode, restores WRF's
  arithmetic (finding FQ25).
- `shinhong_bep_rural_drag` (`bl_pbl_physics = 11` with
  `sf_urban_physics = 2` or `3`, WRF route; finding FQ44). WRF 4.8's
  Shin-Hong takes only the urban share out of its own first-level drag
  under BEP (`bl_shinhong.F90:1560`), while the BEP couple has already put
  the rural drag into `a_u_bep`/`a_v_bep`, so the rural drag is applied
  twice on every column that is not wholly urban, as in WRF's YSU arm. The
  option removes the scheme's whole drag, so it enters once. It matches a
  one-token patch of the native 4.8.1 objects word for word; `false`, or
  exact mode, is WRF's arithmetic.
- `eclipse_dims_every_shortwave` (`ra_sw_physics = 3`, `7`, `14` or `99`
  with `ra_sw_eclipse = 1`, WRF route; finding FQ32). WRF 4.8.1's
  `radiation_driver` hands the eclipse obscuration to Dudhia, GSFC, New
  Goddard and RRTMG shortwave only (`module_radiation_driver.F`); CAM,
  Fu-Liou-Gu, RRTMG-K and GFDL Eta take none, so under the shadow they
  radiate the full sun while the published `ECOBSC` and every other
  scheme dim. The option dims their shortwave outputs (SWDOWN, GSW, the
  direct/diffuse split, the clear-sky and TOA fluxes and the shortwave
  heating) by `1 - obscur` after the call, as woof did before the key
  existed, so default results do not change. Off (exact mode, or
  `--physics-correct-skip FQ32`) those four schemes keep the words they
  computed, WRF's undimmed shortwave; ECOBSC, ECMASK and the shadow track
  are published either way. WRF's fast RRTMG shortwave
  (`ra_sw_physics = 24`) takes no obscuration either; woof does not run it.
- `diff_6th_rate_per_second` (`diff_6th_opt = 1` or `2`, WRF route).
  WRF's sixth-order filter removes the fraction `diff_6th_factor` of the
  2dx mode every step, so its damping per second goes as `1/dt` and the
  solution does not converge as the step shrinks. On a 10 m urban LES,
  doubling `dt` from 0.075 s to 0.15 s doubled the near-ground w variance.
  The option keeps WRF's factor at WRF's step guideline (6 s per km of
  grid spacing) and composes it over the run's `dt`, so the damping per
  second is the same at every step; off (exact mode) it is WRF's
  per-step fraction (finding FQ20). Every correct-mode run off the
  guideline step changes: at 5 s per km a factor of 0.12 filters 0.101
  per step.
  In the tropics, where the step is shortened to 2.5 s per km, this damps
  0.42 times as much as WRF would at that same step. One 12 h case (GFS,
  21 December 2026, 5N 117E, 9 km root and one-way 3 km nest, CUDA)
  compared the two on the 3 km nest; the ranges are four runs that differ
  by one bit at the start, and two for WRF's arithmetic:

  | | default | WRF's per-step fraction |
  |---|---|---|
  | w variance at 2-6 dx (m2/s2) | 0.00435-0.00438 | 0.00357-0.00358 |
  | u variance at 2-6 dx (m2/s2) | 0.0573 | 0.0483 |
  | w noise at the nest edge / inside | 0.42 | 0.40 |
  | mean rain (mm) | 1.72-1.76 | 1.56-1.58 |
  | highest w (m/s) | 9.9-14.8 | 10.7-11.4 |

  The default keeps more small-scale energy and rained about 10% more, with
  no added noise at the nest edge relative to the inside and no instability.
  No observations were compared, so this does not say which is closer to the
  truth. Set `diff_6th_rate_per_second = false` for WRF's strength.

### Observation-driven corrections, each opt-in and off by default

(GF's
is also a quirk correction, so it is on in correct mode):
- `gf_deep_rain_evaporation_booking` (Grell-Freitas, `cu_physics = 3`).
  WRF's deep GF counts the downdraft evaporation it returns to vapour as
  surface rain too, so deep `pret` is 1.29 to 1.66 times the column's
  water loss. The option closes that budget and leaves the tendencies
  unchanged. On five global 120 km cases scored against Stage-IV, the
  24 h bias goes from +0.49 to −0.11 mm and RMSE falls by 1.3 mm. ETS
  at 1 mm falls by 0.02. Evidence:
  [declared-divergences.md](../../components/hex/docs/declared-divergences.md)
  section 2.
- `global-120km-high-top` (or `--vertical-spec` with
  `woof/hex/data/countries/s2s80-v1.json` on a `--physics-row arwen`
  global row) for the polar stratospheric drift. The default global rows
  use MPAS-A v8.4.2's 55 levels and 30 km lid, and native MPAS drifts the
  same way.
  On seven held-out 72 h cases scored against WIS2 radiosondes, the
  90-60S 20 hPa bias goes from −9.98 to −1.75 K and the RMSE from 11.44
  to 2.32 K. The cost is about +0.3 K at 100 hPa, already present at
  hour 0. UGWP non-orographic drag does not help. Evidence:
  [declared-divergences.md](../../components/hex/docs/declared-divergences.md)
  section 1.
- On the MPAS suite route the 50 km lid needs correction FQ35. MPAS
  v8.4.2's MYNN `qsat_blend` has a pole where p reaches the saturation
  vapour pressure, which happens above about 35 km. FQ35 adds the
  NOAA-GSL MYNN-EDMF guards. It is on in correct mode (the route's
  default), and `--physics-correct-skip FQ35` turns it off. This
  correction was RP8 before the 1.1.7 sync and RP9 before the 1.2.13
  sync; upstream took each name for another fault.
- The MPAS suite route also runs the declaration's upper damping as
  MPAS v8.4.2's `&damping` options (`config_mpas_cam_coef`,
  `config_rayleigh_damp_u` and their level counts and timescale). The
  operators match MPAS-8.4.2's own lines, compiled natively, bit for
  bit.

### Run-to-run determinism is an opt-in

By default, data assimilation and
forecasts take the fastest route, and a route may use atomics or reductions
that accumulate in whatever order threads finish, so two identical runs can
differ in the last bits. `WOOF_DETERMINISTIC=1` selects each such route's
ordered variant, which gives the same words on every run (where a route was
ordered before it gained an unordered default, those are the old words).
Exact mode (`GPUWM_WRF_EXACT=1`) and strict numerics (`GPUWM_NUMERICS` or
`WOOF_HEX_NUMERICS` = `strict`) force it on. The test battery sets it, and
so do word gates. Receipts record it under `determinism`
(`woof.numerics.receipt()` and the hex numerics block). The switch is
`woof/determinism.py`. Routes that read it:
- Metal facade whole-array float64 `sum`: block sum by default, NumPy's
  pairwise words under the switch.
- Metal facade float64 `linalg.norm` (whole array, 2-norm): the device sum
  by default, NumPy's host norm under the switch.
- WOOF-RDA does not read the switch: since upstream 1.2.7 (user decision
  2026-12-17) every reverse scatter-add of the `fast`, `4dvar` and
  `global_4dvar` engines sums in one fixed order by default
  (`woof_rda/engines/det_scatter.py`), so two runs give the same gradients
  and byte-identical `an_*.nc`. It is the one route ordered by default,
  because the order costs about what the atomics did. Only
  `WOOF_ZERO_ATOMIC_GATHER=0` (not the default) brings the dynamics
  reverse's atomic scatters back.

## WRF physics and the WRF reference

### Further WRF physics

each held word for word to compiled WRF Fortran
where the port says so:
- SMS-3DTKE (`km_opt = 5`);
- `do_avgflx_em`;
- WRF v4.7.1's Fitch wind-farm scheme word for word, as
  `wind_farm_scheme = "fitch_wrf"` beside upstream's `fitch`, also on hex's
  unequal-area cells. `windfarm_induction = 1` (off by default, as in WRF)
  adds WRF 4.8.x's axial induction correction on hex's cells: the hub
  speed is taken back to free stream before the curves are read, each
  column's cell length is `sqrt(area)` along the hub-level wind, and
  `THRUST` joins the history. It is word for word with WRF 4.8.0's branch
  where the area is `dx*dx` (4.8.1's Fitch is byte-identical); the WRF
  route keeps it under the `fitch` scheme. MAV (with its wake graph from the turbines'
  physical positions) and the V3.5 `windturbines_spec` scheme also run on
  hex's cells; `woof windfarm standard` writes the standard operational
  wind-farm power forecast config, with its choices and measured costs in
  [WIND-POWER-FORECASTING.md](WIND-POWER-FORECASTING.md);
- coupled fire spread and smoke;
- Morrison with CESM aerosol (`mp_physics = 40`, `aercu_opt = 0`);
- TEMPO v3.0.5, the TEMPO that WRF v4.8.1 carries as `phys/TEMPO`
  (NCAR/TEMPO 881614f, byte-identical to the 4.8.1 tree), as the opt-in
  `tempo_version = "v3.0.5"` beside `"v3.2.5"` (the default, unchanged)
  and `"v3.0.3"` (the RRFS v2 pin, unchanged).
  `woof/core/kernels/tempo305` is the v3.0.3 port with the v3.0.4 and v3.0.5
  column-physics changes applied and marked at each site: riming fall-speed
  boost 0.014 (was 0.016), graupel melting ventilation 0.28 (was 0.2), a level
  at exactly 100 % humidity no longer ends cloud condensation for the rest of
  the column, explicit sedimentation keeps the call's first fall speeds through
  its substeps and updates each level by its net flux, and the
  melting-graupel reflectivity fraction is guarded against zero mass. Its
  tempo_init state is v3.0.3's word for word. On the 127-column oracle set the two
  Fortran generations differ in a third of all output words (surface rain
  +3 to +4 %, graupel -6 to -10 %). `tools/tempo_ref/oracle/build_reference_v305.sh`
  builds the referee (TEMPO's own gfortran flags, binary64) and, given the
  path, checks its sources byte for byte against a WRF 4.8.1 tree. WRF
  itself compiles TEMPO in single precision, so a wrf.exe run is not word-exact
  against this binary64 column. `tempo_precision = "mixed"` is refused with v3.0.5.
  The WRF namelist door maps WRF 4.8's `mp_physics = 88` to it: woof's TEMPO
  (id 900) at `tempo_version = "v3.0.5"`, with WRF's `tempo_aerosolaware` and
  `tempo_hailaware` (RunConfig keys of the same names; WRF's default is 0 for
  both, woof's own TEMPO keeps both on) and WRF's driver order (surface
  emission before the call, `SR` = TEMPO's frozen fraction; any run at
  `tempo_version = "v3.0.5"` now writes SR and RAINNCV that way). A wrfinput that
  real.exe wrote for 88 restores through the WRF-input door, without the
  number and aerosol fields of the packages that are off; its zero
  `QVGRAUPEL` is accepted and the graupel volume is formed on the first call.
  With a switch off, the column is TEMPO's documented non-aware column, word for
  word with TEMPO 881614f's Fortran on the 127 oracle columns
  (`TEMPO_ORACLE_AWARE=off`). WRF 4.8.1 itself runs those configurations
  through undefined behaviour: its microphysics driver passes `nc`, `nwfa`,
  `nifa`, `ng` and `qb` to TEMPO whether or not their packages exist, so the
  absent ones alias the unused scalar slot 1 and TEMPO treats them as present
  (prognostic cloud number from that slot), and with the aerosol package off
  the surface emission reads the 1x1 `qnwfa2d` dummy at every point. Exact
  mode therefore refuses `mp_physics = 88` with either switch off, by name;
  correct mode runs it. On a 9 km 101x81x50 case (1 h, `tools/wrf481_tempo88`)
  the first three steps agree with wrf.exe to rounding (after one step T differs
  by at most 1.6e-7 of its range), but wrf.exe forms rain from about 0.01 g/kg
  of cloud within four steps through that slot's near-zero cloud number while
  the documented column forms none in the hour (wrf.exe 11.9 mm summed RAINNC,
  0.17 mm at most). Separately, WRF compiles TEMPO in single precision and
  woof runs it in binary64: on the 127 oracle columns with both switches off
  the two builds differ in surface rain by 0.2 to 1.4 % and in temperature by
  up to 0.9 % of a level's value;
- RRTMG-K (`ra_lw_physics = ra_sw_physics = 14`, only as the pair), held
  bit for bit to compiled WRF 4.7.1 on oracle columns. It reuses the
  legacy RRTMG kernels and ports only K's differences. `aer_opt`,
  `icloud = 2/3` and `rrtmg_spectral_output` are refused with K by name.
  Beyond WRF, whose K ignores it, `ghg_input = 1` gives K legacy RRTMG's
  time-varying CO2, N2O, CH4, CFC-11 and CFC-12 from the CAMtr table at
  every radiation call, in both spectra and on both routes; unset, K
  keeps WRF's fixed gases bit for bit. A K-only WRF namelist still
  imports without it, as wrf.exe ran; a WRF tree mixing K with another
  RRTMG-family domain under `ghg_input = 1` refuses at import. Hex runs it on its generic column seam (R1), bit for
  bit with the WRF route's adapter on the same columns; a 1 h forecast on
  the `edi-vr` variable-resolution mesh takes 0.184 s/step on CUDA (A6000)
  and 0.282 s/step on Metal (M3 Max);
- every WRF-Solar EPS perturbation of WRF 4.8.1 (`multi_perturb = 1`):
  `pert_farms` (FARMS, `swint_opt = 2`), `pert_deng` (Deng,
  `shcu_physics = 5`), `pert_thom` (Thompson), `pert_cld3`
  (`icloud = 3`), `pert_mynn` (MYNN) and `pert_noah` (Noah), each hook's
  Add/Remove held word for word to compiled WRF 4.8.1 with the pattern
  injected (`tests/test_wrfsolar_eps_wrf471_oracle.py`,
  `tests/test_wrfsolar_eps_wrf481_oracle.py`). The same six run on hex's
  FARMS, Deng, Thompson, cloudiness, MYNN and Noah seats. Member `m` of
  an ensemble runs `nens = cfg.nens + m`, so member 0 is the
  single-member run; `python -m tools.wrfsolar_eps_ensemble CONFIG
  --members N --out DIR [--run]` writes and runs the members of one
  trajectory. Off, no EPS kernel is built or launched. WRF's Deng Add
  scales w by `pert_deng_t`; correct mode reads `pert_deng_w`
  (`eps_deng_w_factor`, FQ16).

### WRF 4.8.1 as the reference (in progress)

`wrf_reference` accepts
`"4.8.1"` (the default), `"4.8.0"` and `"4.7.1"`. The pin for 4.8.1 is the
`v4.8.1` tag commit plus its submodule commits, because the release
tarball ships the submodules empty. `tools/wrf481_source` records the
sha256 of every WRF file the repository cites, in 4.8.1 and in 4.8.0, and
names the change behind each file that differs. A WRF 4.8.1 namelist
imports under the 4.8.1 Registry, which has the same keys and defaults as
4.8.0's. The scheme fixes in 4.8.1 are being ported one family at a time.
Until a family lands, a run receipt that says `"4.8.1"` also lists the
changes the engine does not run yet (`wrf_reference_pending`). Of the 43
dycore, advection, nesting and diffusion oracle lanes, 22 are re-pinned to
4.8.1 with their fixtures as they are: no routine they exercise differs
from what they are pinned to, 4.6.1, 4.7.1 or 4.8.0 (`tools/wrf481_source/lanes-v4.8.1.json`,
built by `python -m tools.wrf481_source.lanes`). Two are built against
native 4.8.1: `tools/wrf481_dycore_confirm`, and a second SMS-3DTKE tile
record (`tools/sms3dtke_wrf471_oracle`). The other 19 wait for the port
that changes their words, or (the HRRR WRFV3.9 advection lane) stay
referees of the fork they were built against. Of the 25 radiation and solar lanes, 13 are
re-pinned to 4.8.1 and one, the native solar replay, is built against
4.8.1. The other 11 stay referees of the code they were built against:
the pre-4.8.0 equation of time (`solar_generation = "wrf_461"`), the
guard-only RRTMG edits made since 4.6.1, or (for 4.6.1 topographic
radiation) the surface-layer routines its case reaches. Five of them cite
no WRF file that the ledger can compare. Noah-MP 5.2.2 stays excluded on licence
grounds.
The 4.8.1 dycore change R1 is in: on a specified or nested domain, the
lateral MU relaxation computed on RK stage 1 is now added to the mass
update on all three stages, while Omega keeps the stage tendency alone.
`mu_relax_generation = "wrf_481"` is the default, and `"wrf_471"` keeps
the 4.7.1/4.8.0 stage-1-only form. Inputs from an older real.exe select
`"wrf_471"` automatically. This changes the words of every
specified-boundary run. R4 needs no engine change, because the face masses
already read the boundary column there. The new lane
`tools/wrf481_dycore_confirm` is word-exact in exact mode against native
4.8.1 and 4.7.1 on CUDA and Metal.
The WRFPLUS TL/AD (`woof.grad.wrfplus`, the 4D-Var window) follows both
generations: at `"wrf_481"` it linearises the held relaxation row and its
add in every stage's mass update. WRFPLUS 4.8.1 did not update its own
`advance_mu_t` TL/AD, so this is the derivative of woof's primal, not a
WRFPLUS 4.8.1 replay. Its float base matches the strict primal word for
word in both generations. The 4D-Var receipts (L1 gate, OSSE, G3) are
recorded at both `wrf_471` and `wrf_481` (`WOOF_VAR4D_GENERATION`, default
`wrf_481`). The 4D-Var gate of record is compiled WRFDA 4.8.1 + WRFPLUS 4.8.1
(`tools/wrfda_oracle`, `VER=4.8.1`), and 4.7.1 stays selectable. WRFPLUS
4.8.1's own TL/AD still linearise 4.7.1's relaxation, so they mismatch its
forward, and woof does not replay that.
The 4.8.1 diffusion changes R2 and R3 are in. Under diff_opt 1, the v
row of the horizontal mixing now carries the mass term, as u already did.
Under km_opt 5 (SMS-3DTKE), three fixes apply: the downward free-atmosphere
length uses the right sign, gamu and gamv are zeroed in non-convective
columns, and hfxpbl is scaled by pth1 only once.
`diffusion_generation = "wrf_481"` is the default, and `"wrf_471"` keeps
the older arithmetic. Inputs from an older real.exe select `"wrf_471"`
automatically. This changes the words of every diff_opt 1 run and every
km_opt 5 run. The confirm lane's diff_opt 1 and km_opt 5 arms are
word-exact against native 4.8.1 and 4.7.1. A second SMS-3DTKE tile record,
taken from byte-unmodified WRF 4.8.1, is word-exact as well.
The WRFPLUS TL/AD follows both diffusion generations: at `"wrf_481"` its
diff_opt 1 v row carries the column mass, as the primal's does. WRFPLUS
4.8.1 did not update its own `horizontal_diffusion` TL/AD, so this is the
derivative of woof's primal. km_opt 5 stays outside the TL/AD, which
refuses the TKE scalar. The TL/AD no longer refuses any 4.8.1 generation;
`boulac_generation` never reaches it, because it refuses PBL schemes and
`physics = "wrfplus"` swaps them for WRFPLUS's surface drag.
Radiation and solar have no 4.8.1 change: the radiation driver and every
scheme file are byte-identical to 4.8.0, so `solar_generation = "wrf_480"`
(the default) is the 4.8.1 code. The only exception is a tile-padding
change in fast RRTMG longwave (`ra_lw_physics = 24`), which WOOF-ArWen
refuses at import. `tools/wrf480_solar_replay` now also runs against the
strict 4.8.1 build's own `radconst` and `calc_coszen`. It is 0 of
257,248,756 words different on CUDA, in exact mode and by default.
Cumulus has one 4.8.1 change: Grell-Devenyi (`cu_physics = 93`) no
longer zeroes its APR_* accumulators on a restart. WOOF-ArWen's restart
already carries them, and they are restart-only fields that nothing else
reads, so no engine change is needed. Of the 34 cumulus and shallow
convection lanes, 21 are re-pinned to 4.8.1. The Grell-Devenyi lane is one
of them: its cases start cold, where 4.8.0 and 4.8.1 zero the same
fields. The strict 4.8.1 build's own `module_cu_gd.o` reproduces the
committed oracle answers byte for byte, and the CUDA kernel matches them
at 0 ULP in exact mode and by default. The other 13 lanes are held. GF
stays the `cu_gf_version = "wrf_461"` referee, because 4.8.0 replaced GF
with GFL. CAM-ZM, CAM-MGMP and UW shallow name `phy_init`, and some
routines it calls changed after 4.6.1. Nine cite no WRF file that the
ledger can compare.
The 4.8.1 BouLac and k-epsilon fixes P1 and P2 are in. Both PBL schemes
(bl_pbl_physics 8 and 17) now use the correct sign for the downward
mixing length's last step in a layer of constant theta.
`boulac_generation = "wrf_481"` is the default, and `"wrf_471"` keeps
the older arithmetic of 4.6.1 to 4.8.0. Inputs from an older real.exe
select `"wrf_471"` automatically. This fix was already the second key of
correction ML1, `pbl_boulac_down_sign`. So the default words do not move.
At `"wrf_481"` the fixed sign is WRF's own arithmetic, so exact mode uses
it too, and the key is read only at `"wrf_471"`. MYNN's copy of the
routine is unchanged in 4.8.1, so ML1's MYNN key is unchanged. BouLac and
k-epsilon are word-exact in exact mode against byte-unmodified 4.8.1
Fortran (`tools/boulac_wrf461_oracle`, `tools/keps_wrf471_oracle/wrf481.sh`).
Of the 48 PBL, surface-layer and drag lanes, 18 are re-pinned to 4.8.1,
and the BouLac, k-epsilon, Shin-Hong and KIM GWD lanes that carry 4.8.1
records count as built. The other 26 are held. The MYNN-SFC replay
(`mynn_sfclay_variant = "mynnsfc_b66187f"`) is re-pinned: 4.8.1 carries
the same MYNN-SFC and MYNN-EDMF submodule commits, and its sea-ice
wrapper's only change (USTM always blended) is inert where WRF passes
USTM. Some keep the older generations'
referees (BouLac 4.7.1, k-epsilon 4.6.1, Shin-Hong 4.6.1, km_opt 5). Some
wait on a 4.8.1 rebuild (the surface layer's sea ice), or pin the
sfclayrev code that 4.8.0 gave KIM's form drag. Some reach MYNN, YSU or
MYNN start-up code that changed in 4.7.1 or 4.8.0. Nine cite no WRF file
that the ledger can compare.
The 4.8.1 KIM drag change P4 is in. 4.8.1 has two changes:
- It drops the "no drag where ELVMAX <= 50 m" test.
- It takes the nonhydrostatic factor's Froude number from the half width
  of the sub-grid orography and clips the factor at -1.

Both are selected with `gwdo_version = "wrf_481"`. Like `"wrf_480"` it
is opt-in, and a WRF 4.8.1 namelist with `gwd_opt = 1` imports it. The
engine default stays `"wrf_471"` until the static ELVMAX producer lands.
Both 4.8 generations are word-exact in exact mode on CUDA and Metal
against the native builds (`tools/gwdo_kim_wrf480_oracle/build481.sh`).
The 4.8.1 sea-ice change P13 makes the SFCLAY/SFCLAYREV wrappers start
their open-water call from the incoming USTM. The Noah/Noah-MP wrapper port
already did this, and 4.7.1 and 4.8.0 read the field uninitialised, so no
forecast words move.
The 4.8.1 physics fixes P6 and P7 are in. P6 is HAILCAST's ice factor,
which 4.8.1 divides by 7 where 4.6.1 divided by 5.
`hailcast_version = "wrf_481"` selects it, generated from the 4.8.1 Fortran
like the other two stone models. Its libm calls use the referee's float
and double routines, so it matches its gfortran oracle word for word in
exact mode on CUDA and Metal. The default stays `wrf_39_noaa`, the
operational HRRR stone, which divides by 5. The hex MPAS diagnostic
defaults to `wrf_481`.
Hex MPAS runs that enable HAILCAST without naming a version now get
`wrf_481` (was `wrf_461`), and the state carries no version, so there is no
restart guard.
P7 is the fog settling flux under `grav_settling`
1 or 2: 4.8.1 settles the layer above each interface (upwind) where
4.7.1 and 4.8.0 used the two layers' mean. `fogdes_version = "wrf_481"`
is the default, and `"wrf_471"` keeps the older form. Inputs from an older
real.exe select `"wrf_471"` automatically. Both generations are word-exact
against their WRF release on CUDA and Metal
(`tools/fogdes_wrf461_oracle`, now built for 4.6.1 and 4.8.1).
The surface FogDES change in 4.7.1 (land-use categories read from MMINLU)
was already in.
The 4.8.1 RUC LSM fix P12 is in. WRF 4.8.1 sets `ilnb=1` before the
snow-layer branch, so a thin snow pack no longer reads the previous
column's layer count. `ruc_generation = "wrf_481"` is the default, and
`"wrf_471"` names the 4.6.1 to 4.8.0 module. Inputs from an older
real.exe select `"wrf_471"` automatically. The forecast RUC column
already used `ilnb=1` (ledger L2), so no forecast words move at either
value. The old read is undefined and depends on column order, so it is
reproduced only on the host oracle path and with per-column seeds.
Against byte-unmodified Fortran on a thin-snow fixture (land and sea
ice), both generations are word-exact on the host, CUDA and Metal
(`tools/ruc_wrf461_oracle/build_wrf481.sh`,
`tests/test_ruc_wrf481_ilnb.py`).
The 4.8.1 microphysics changes P10 and P11 are in. In UDM (mp_physics
27), the rain fall now loads every level with positive rain and writes
every level back after the semi-Lagrangian step, so rain below 1e-9 kg/kg
is no longer zeroed there. `udm_version = "wrf_481"` is the default;
`"wrf_480"` and `"wrf_471"` keep the older releases. In WDM7 (mp_physics
26), the rain fall limits each level's outflow and inflow to the mass and
number present, and graupel and hail wet growth now switch off their ice
and snow collection, using 4.8.1's new wet-growth constants.
`wdm7_version = "wrf_481"` is the default, and `"wrf_461"` keeps the
4.6.1-4.8.0 module. Namelists from older releases select the older
generation. This changes the words of every UDM and WDM7 run. UDM is
word-exact against native 4.8.1 and 4.8.0 on CUDA and Metal. WRF 4.8.1's
WDM7 reads wet-growth terms left over from another grid point, or never
set, so its output can change from one run to the next (finding FQ15).
WOOF computes each point's own terms. It is word-exact against native
4.8.1 with that one guard removed, except for one reflectivity word that
is NaN in WRF and -35 dBZ in WOOF; 4.6.1 has the same reflectivity word.
Its rain fall also loses rain, and default WDM7 runs correct that:
`wdm7_rain_fall_conserves_water` (finding FQ21) is on in correct mode, so
default WDM7 results change again. It matters for heavy rain at long
steps: over 30 minutes on idealised storm columns, native 4.8.1's rain
was within 0.2% of the corrected build's at 6 and 20 s steps, and 10 to
14% low in the heaviest column at 60 s. Exact mode does not apply it.

Four schemes keep an upstream change to WRF in exact mode, so an exact-mode
forecast with them can differ from WRF:

- WDM7 (`mp_physics = 26`): each level's rain outflow is limited to the rain
  it holds (`docs/wdm7_oracle_known_deltas.md` has the measured size).
- WDM6 (16): its rain fall conserves water where WRF's loses it
  (`docs/wdm6_oracle_known_deltas.md`, section 5).
- Morrison (10): negative mass left by a cancelled source does not fall out,
  the deposition-nucleation vapour is capped, and a non-finite freezing rate
  is evaluated again in wider arithmetic.
- Aerosol-aware Morrison (40): negative mass does not fall out.
The 4.8.1 SFIRE fix P15 needs no engine change. Under
`fire_upwind_split = 1`, WRF 4.7.1 and 4.8.0 took the x upwind of a
negative x wind from the y difference (`diffRy`); 4.8.1 uses `diffRx`.
WOOF has always used `diffRx`, as its corrected regime referee did, so
the 4.7.1/4.8.0 split-advection arithmetic was never reproduced and is
not selectable. The SFIRE oracle now builds against byte-unmodified 4.8.1
(`SFIRE_WRF_RELEASE=4.8.1`): its routine corpus is word-identical to
4.7.1's, and its regime corpus compiles 4.8.1's own split form.
Of the 22 fire, wind-farm, lightning and diagnostics lanes, 7 are
re-pinned to 4.8.1 and the SFIRE lane counts as built. The other 14 are
held: the Fitch lanes keep their 4.7.1 referee, and the rest reach
dycore, radiation, I/O, OASIS coupler or pressure-level routines that
changed after their pin, or cite no WRF file the ledger can compare.
Of the 41 microphysics lanes that cite a WRF file, 22 are re-pinned to 4.8.1. The native NTU
4.8.1 lane is built against 4.8.1. The other 18 stay referees of the
generation they were built against: NSSL, NTU, UDM, WDM5-7 and WSM3/5/7
changed after their pin, and fogdes, hailcast and Ferrier reach changed
routines. The 4.8.1 `radar_init` adds only hail set-up, which the
re-pinned schemes never read. Of the 30 land, urban, lake and ocean
lanes that cite a WRF file, 10 are re-pinned. The six that run Noah-MP are held, because the
Noah-MP submodule differs at every release and the ledger never opens
it. The rest reach routines that changed after their pin, and two urban
lanes' own source pins differ from the release tree as well.
The 4.8.1 Shin-Hong change P3 is in (bl_pbl_physics 11).
`shinhong_version = "wrf_481"` is the new default; `"wrf_480"` and
`"wrf_461"` keep the older releases, and namelists from older releases
select them. 4.8.1 revises the optional stratocumulus-top mixing
(`shinhong_scu_mixing`): the cloud-top search now continues the
bulk-Richardson search on liquid-ice virtual potential temperature, and
it runs again after the stable-layer search. The search no longer
switches the PBL flag on.
It also changes the default path in these ways:
- The entrainment ratio is `1 + 5 u*^3/w*^3`, capped at 2.
- The scale-aware momentum and moisture gammas are applied after the
  entrainment block.
- The `w*` test of the length scale is `|w*| > 1e-15`.
- Under `shinhong_nonlocal_flux = .false.`, the counter-gradient heat flux
  now feeds the TKE production.
These change the words of every Shin-Hong run. Both generations are
word-exact against their native WRF objects in exact mode on CUDA and
Metal (0 of 543,816 words on the 1,161-column corpus of
`tools/shinhong480_oracle`, which now also carries a 4.8.1 output).
4.8.1 drops the 1/Exner factor on the condensate terms of the
liquid-ice potential temperature. That term is read only under
`shinhong_scu_mixing` (off by default) and is reproduced as written.
On hex meshes (`woof hex forecast --physics bl_pbl_physics=11`), the
4.8 generations read each cell's own grid spacing, the
`len_disp / meshDensity**0.25` that Grell-Freitas and New Tiedtke read.
The scheme takes its spacing per column (`dxmeter`); WRF's driver gives
every column the one `dx`. Before this, every cell of a variable-resolution
mesh was mixed as if it had the finest spacing. This applies in both
physics modes. Through the per-column kernel, the corpus gives the native
4.8.1 objects' words (0 of 543,816 differ). With the six grid spacings mixed
in every launch, each column keeps the words of a launch at its own spacing.
On a uniform mesh nothing changes. `shinhong_version =
"wrf_461"` takes one `dx, dy`, so it is refused on a variable-resolution
mesh. The WRF route is unchanged.
Urban at 4.8.1: BEP and BEP+BEM need no port. `module_sf_bep.F`,
`module_sf_bep_bem.F`, `module_sf_bem.F`, `module_bep_bem_helper.F`, MYJURB,
`bl_ysu.F90`, and the Noah and Noah-MP BEP coupling blocks are unchanged
from the 4.7.1 sources the urban oracles pin, and 4.8.1's
`module_sf_urban.F` is 4.8.0's (the `urban_ucm_generation = "wrf_480"`
pin), whose changes reach only the single-layer canopy. What 4.8.0 adds is
Shin-Hong under BEP: `bl_shinhong.F90` takes the BEP terms (`flag_bep`) as
YSU does. `sf_urban_physics = 2` or `3` with `bl_pbl_physics = 11` is now
admitted at `shinhong_version = "wrf_481"` or `"wrf_480"`; `"wrf_461"`,
which has no BEP arm, is refused. Exact mode is word-exact against the
native WRF 4.8.1 objects on 144 BEP columns
(`tools/shinhong480_oracle/build_bep.sh`, `bep_columns.py`). Like YSU,
WRF's arm keeps the rural share of its own first-level drag while the BEP
couple has already put that drag in `a_u_bep`, so it is applied twice.
Correct-mode FQ44 (`shinhong_bep_rural_drag`) drops the factor, matching a
one-token patch of the same objects word for word. No default run
changes: the combination was refused before. WRF 4.8.1's MYNN takes no BEP
terms, so BEP still refuses MYNN. SLUCM+BEM v2.0 (wrf-model/WRF PR 2452)
is not merged upstream and is not ported.
The 4.8.1 NTU change (mp_physics 56) is in. 4.8.1 replaces the scheme's
own gamma routines with Fortran's `LOG_GAMMA` and `GAMMA` intrinsics and
computes the radar reflectivity and effective radii inside the scheme.
`ntu_version = "wrf_481"` is the new default; `"wrf_480"` and `"wrf_471"`
keep the older releases, and namelists from older releases select them.
gfortran calls the C library's `lgammaf` for `LOG_GAMMA`, so the result
depends on the C library. The referee is the gfortran 13.3 build run
under glibc 2.43, whose `lgammaf` is correctly rounded. glibc 2.39
misrounds about 28 percent of arguments. The device `LOG_GAMMA` is the
MIT FDLIBM binary64 `lgamma`, rounded once, with two listed words. It
equals glibc 2.44's `lgammaf` on all 2^32 inputs
(`tools/ntu_wrf481_oracle/lgammaf_exhaustive.py`). wrf_481 is word-exact
against native 4.8.1 in exact mode on CUDA and Metal, in every
prognostic, surface and reflectivity word of five batches
(`tests/data/oracles/ntu481`). The 4.8.0 control batches are word-exact
too. At wrf_481, `REFL_10CM` is the scheme's own reflectivity, as in
WRF's driver; older generations keep WOOF's operator. WRF's reflectivity reads the melting fractions at levels without
hydrometeors from stack memory that was never set. WOOF uses 0 there in
both modes. Stock 4.8.1 never turns on the scheme's effective radii, and
neither does WOOF; the launcher can write them for the oracle
(`has_req`), which matches native 4.8.1 too.
The WRF-Chem changes (4.8.0 C1, 4.8.1 C4-C7) are in. `chem_prep_version
= "wrf_480"`, the new default, gives chem the dry density `1/alt`, as in
WRF 4.8.0 and 4.8.1. `"wrf_471"` keeps the moist `(1/alt)*(1+qv)` of
4.6.1 and 4.7.1, and namelists from those releases select it. The key is
read only where chem runs. C4 (temperature from dry theta under
`use_theta_m`) was already WOOF's arithmetic. C5 (core-shell LW dust),
C6 (Grell convective transport) and C7 (volcanic emissions, HCl/CH3Cl
guards) sit in paths WOOF does not run. chem_prep is word-exact against
a byte-unmodified 4.8.1 build (`tools/chem_wrf481_oracle`) in exact mode
on CUDA and Metal. WRFDA 4.8.1's 3D-Var reproduces 4.7.1's
tutorial word for word: every diagnostic file and all 173 analysis
variables match (`tools/wrfda_oracle/wrf481-3dvar-identity.json`). So
the 3D-Var port, graded against 4.7.1, carries. The WRFPLUS TL/AD lane
re-pins: 4.8.1 leaves every TL/AD routine it runs unchanged. 4D-Var
and FGAT re-pin to WRFDA 4.8.1 + WRFPLUS 4.8.1, built from the v4.8.1
recursive clone; WRFDA's `var/` has no code change. WRFPLUS 4.8.1's
nonlinear model picks up the `advance_mu_t` change, but its
tangent-linear and adjoint code does not.

### 1,024-level columns on the WRF route

The acoustic solve, Thompson, UDM and RCON reach 1,024 levels upstream. The
fork is lifting the rest of the WRF route to the same depth, one scheme
family at a time. Depths that ran before compile the source they compiled
before, so their output words do not move. Lifted so far:
- RTE+RRTMGP longwave and shortwave, and legacy RRTMG longwave (256 before;
  WRF's cap layers above the model top ride on top of the 1,024). Legacy
  RRTMG shortwave has no fixed bound.
- The implicit vertical advection solve (`zadvect_implicit`), 256 before.
- A partial-depth nest's implicit solve, 128 before.
- Vertical interpolation from a source of up to 1,024 levels on the GPU;
  above 255 source levels it ran on the CPU bridge before.
- The acoustic solve on CUDA. It was declared to 1,024 levels, but past 256
  its file did not compile: the opt-in `WOOF_ACOUSTIC_KPAR` kernel in it needs
  more shared memory than CUDA allows. Those depths now compile without it.
- Eta ladders in `woof domain` and in a nest's own `eta_levels`.
- WSM3, WSM5, WSM6, WSM7, WDM5, WDM6 and WDM7 microphysics with their
  reflectivity (256 before). Past 256 levels the column arrays sit in a
  device workspace instead of the thread's frame, a chunk of columns at a
  time near 2 GiB, which preflight prices.
  On Metal, WSM7 and WDM7 keep them in thread memory at every depth: in the
  workspace they gave some copies of a column other words (cause not known).
  WDM7's reflectivity is a separate kernel and uses the workspace.
- New Goddard longwave and shortwave (`ra_lw_physics` and `ra_sw_physics`
  = 5). Past 256 levels (128 on Metal) the column arrays sit in the same
  workspace. On CUDA, 256 levels or fewer still keep them per thread, about
  1.5 KB a level: an 8 GB card runs out of memory at 128 levels.

On Metal, default Thompson (`mp_physics` 8) and the aerosol-aware fallout
(28 and 38) did not compile for columns of 769 to 1,024 levels: Apple's
compiler crashed. That one size now keeps its
larger functions out of line. Shallower sizes compile as before. Copies of the
same columns side by side gave the same words at 500, 750 and 1,000 levels, in
six processes each, beside a case known to fail there.

When the kernel warm-up cannot build a kernel, it now prints the kernel's name
and the compiler's error. The run goes on until it needs that kernel.

A scheme that is not lifted yet still refuses a deeper column by name in
`woof check`; [the level table](LES.md) lists each bound. The deep per-thread
frames are priced by preflight and are large on a large card. The exception is
vertical interpolation from a source of 256 levels or more: preflight does not
know the source's level count, so that frame (up to 8,456 B a thread) is not
priced.

### 256-level columns for WSM3, WSM5, WSM7, WDM5 and WDM7

These five
microphysics units (`mp_physics` 3, 4, 24, 14 and 26) keep their level
arrays per thread, sized by a compile-time `*_KMAX` tier, and the ladder
ended at 80 levels. It now has 128 and 256 tiers: a column of 80 levels or
fewer compiles the unchanged source (every output word is the same), a
deeper column compiles the same source at the next tier, and preflight
prices the deeper per-thread frame (WSM3 and WSM5 22,560 B, WSM7 28,720 B,
WDM5 36,896 B and WDM7 38,960 B at 256, against 7,000-12,000 B at 80).
On the WRF route a column past 256 levels, to 1,024, keeps the arrays in a
device workspace instead (WSM6 and WDM6 always did), with the same words.
Hex runs these through the generic column seam and stops at its own 256. WSM6 and WDM6 already ran 256 levels on
a column workspace; the five here keep the per-thread arrays, so a
256-level run reserves several GiB of local memory on a large card
([the frame table](../kernel_local_memory_bounds.md)). On the hex
option matrix's 149-level case the WSM3, WSM5, WSM7, WDM5 and WDM7 rows
run on CUDA.

### 256-level columns for the GSFC shortwave scheme

`ra_sw_physics=2`
was refused above 128 layers: its per-column arena (every array's extent
and offset) and the entry point's `zero[]` were literals for a 128-layer
column. They are now expressions of `GSFC_KMAX`, whose source default is
128, so a column of 128 layers or fewer compiles the unchanged-meaning
source (the oracle fixture words and a raw-bit comparison at nz = 49 and
128 are identical) and a deeper column adds `-D GSFC_KMAX=256`. The
local frame stays 0 B at both tiers; the arena grows from 32,677 to 62,885
words per column (535 MB to 1.03 GB for the 4,096-column chunk) and
preflight prices it by tier. Past 256 is refused by name. Hex does not
offer `ra_sw_physics=2`, so only the WRF route is affected
([the record](../kernel_local_memory_bounds.md)).

### 256-level columns for GFDL Eta radiation

`ra_lw_physics` and
`ra_sw_physics` 99 were refused above 81 layers. That was a limit of this
port, not of WRF. Stock `module_ra_gfdleta.F` sizes its model-level arrays
from `kte`, and its `NL=81` is the ozone climatology's fixed pressure grid,
which it interpolates to any model grid. The port's transcription gives
every per-column array fixed storage, generated at 81. The same lowering
is now regenerated at 256 (`tools/gfdleta_wrf461_oracle/build_tier.py`)
into `gfdleta_column_l256` and `gfdleta_co2_init_l256`:
- A column of 81 layers or fewer runs the unchanged units.
- A deeper column runs the 256-layer units.
- Past 256 is refused by name.

Both tiers are tested word for word:
- Forcing the deep tier onto the 12- to 60-layer WRF fixtures reproduces
  every word.
- A 256-layer column matches the byte-unmodified WRF 4.6.1 module run at
  256 layers in strict numerics, for every CO2/ozone table word and every
  output word.

The deep column workspace is 1.30 MB per slot, against 234 KB. Preflight
prices it by tier, and `column_chunk` is the lever at both tiers.

### 256-level columns for Fu-Liou-Gu radiation

`ra_lw_physics=7`
(with `ra_sw_physics=7`) was refused above 100 layers, stock WRF's
`nvx = 100` scratch bound. The generators now emit that bound as the
macro `FLG_NVX`, whose source default is the stock 100: every column of
100 layers or fewer compiles stock WRF's bound, and its SASS is identical
to the previous kernel's on sm_86, sm_100 and sm_120 in both numerics
modes. A 101 to 256 layer column adds `-D FLG_NVX=256` and is checked
word for word in strict mode against WRF's `module_ra_flg.F` with only
`nvx` raised to 256 (the patch, its hash and why it changes no
arithmetic are in `woof/data/wrf_radiation/flg/PROVENANCE.md`). In the
forecast column the per-level storage was already a global workspace
sized by the column, so the local frame does not grow (928 B on sm_86 at
both tiers); the workspace grows from 30,301 to 77,101 words per column
at 100 and 256 layers. Columns are launched in chunks of about 2 GiB of
workspace, which admission prices; one launch over 8 GiB overflowed the
kernel's 32-bit offset. Past 256 is refused by name. The hex option-matrix row runs on CUDA at 149
levels ([the record](../kernel_local_memory_bounds.md)).

### KF-family capped-downdraft rain floor is a quirk correction

When
`KF_cup_PARA` caps the downdraft (`DDINC = TRPPT/TDER`), binary32
`TDER*DDINC` can round one ulp above `TRPPT`, and the bare
`TRPPT - TDER` then gives about -2e-10 mm of `RAINCV` for the whole
`NCA` window, at any level count; on the hex option matrix's 149-level
case that drove `RAINC` below zero and the forecast stopped. KF-eta,
KF-CuP and MSKF now floor the flux at zero under
`kf_capped_downdraft_rain_floor` (correct-mode FQ11, on by default); in
exact mode each kernel is WRF's bare subtraction byte for byte (WRF
4.7.1 and 4.8.1 carry no floor at `module_cu_kfeta.F:1821`,
`module_cu_kfcup.F:2721` or `module_cu_mskf.F:5840`). WRF's own Fortran
gives 0 on the KF-CuP column, as the strict port does; the negative is
the default arithmetic's (`tests/test_kfcup_capped_downdraft_gpu.py`).

### Clear-sky surface shortwave in history

RRTMG and RTE+RRTMGP
(`ra_sw_physics = 4`) publish `SWDOWNC`, `SWDDIRC` and `SWDDNIC`, the
clear-sky surface global, direct and direct-normal irradiance that
`RRTMG_SWRAD` computes (`module_ra_rrtmg_sw.F:11522-11527`; zero at
night). WRF keeps them in state but not in history, so, like `SWDDNI`,
they are additions to its history. They hold the radiation call's value
between calls, as WRF's do under `swint_opt = 1`. The legacy RRTMG words
match WRF 4.6.1's Fortran bit for bit
(`tests/test_rrtmg_legacy_column_oracle.py`). On RTE+RRTMGP the paired
all-sky/clear-sky kernel folds one more surface row, the clear direct
beam; every other output keeps its words.

The fast form of RTE+RRTMGP is the default in fast numerics since 1.2.13. It
runs up to 191 radiation layers on CUDA and 127 on Metal, cap layers
included; a deeper column needs more shared memory than the device allows and
takes the ordinary solvers without a word. Asked for by name
(`GPUWM_RRTMG_FAST=1`, or `WOOF_FWD_SPEED_ALL=1`) it does not fall back:
`woof check` refuses such a column on CUDA, and on Metal the run stops with
Metal's own message. AMD cards (limit not measured) and the host backend (no
limit) are not refused.

### Dudhia shortwave: aerosol and eclipse inputs

The Dudhia shortwave column routines (`ra_sw_physics = 1`;
`dudhia_shortwave_columns`, `dudhia_shortwave_levels`) take SWRAD's
two optional inputs. `pm2_5_dry` and `pm2_5_water` (WRF-Chem aerosol)
add to the clear-air scattering, and a per-column `obscur` dims the
top-of-atmosphere flux to `SOLCON*(1-obscur)` (solar eclipse). Every
output word equals WRF v4.6.1's on a new aerosol/eclipse column oracle
(`tools/dudhia_sw_wrf461_oracle/build_terms.sh`,
`tests/test_dudhia_sw_wrf461_parity.py`), in the default and strict
builds. Without the inputs the kernel gives the same words as before.
SWRAD has no slope term: WRF applies slope radiation in the surface
driver. The forecast adapter passes the eclipse obscuration (`ecobsc`)
to the kernel as `obscur`, as WRF 4.6.1 does, instead of scaling its
outputs afterwards: outside an eclipse (`obscur = 0`) the words are the
same, and during one the heating, SWDOWN and GSW come from the dimmed
SOLTOP (so a fully obscured sun returns SWRAD's night path). It still
runs without chemistry. Other schemes are unchanged.

The eclipse is applied once, inside the shortwave call, whichever
longwave scheme the shortwave is paired with. A shortwave scheme that
dims its own incoming solar flux (Dudhia's SOLTOP, legacy RRTMG's
`SCON = SOLCON*(1-obscur)`) declares it, and a mixed LW/SW selection
now takes that declaration from its shortwave scheme. Before, only a
Dudhia shortwave was recognised inside a mixed selection, so legacy
RRTMG shortwave (`ra_sw_physics = 4` with
`ra_rrtmg_variant = "rrtmg_legacy"`) with a different
`ra_lw_physics` (or none) was dimmed in its SCON and then again by the
driver's after-the-call transmission, giving `(1-obscur)**2` where WRF
gives `(1-obscur)`. Its words now equal the 4/4 pair's
(`tests/test_eclipse_composed_radiation.py`). Shortwave schemes that do
not dim natively (RTE+RRTMGP, the default `ra_rrtmg_variant`, among
them) keep the after-the-call transmission, applied once. For CAM, FLG,
RRTMG-K and GFDL Eta, which WRF never dims, that transmission is
correction FQ32 (`eclipse_dims_every_shortwave`): exact mode skips it.
FLG holds its columns flat; the eclipse geometry now takes the domain's
(ny, nx) shape, so an FLG run inside an eclipse window no longer stops
on a shape mismatch when it dims, and ECOBSC/ECMASK are (ny, nx).

## Hex (MPAS) model

### Hex (MPAS) parity with WRF's options

The goal is for the hex model
to accept the options WRF does, reusing WRF's column implementations
rather than copies, and to refuse by name what it cannot yet do. Landed:
- `woof go` runs hex with `[model] engine = "hex"` (regional route);
  WRF's severe-weather keys there (`lightning_option`, `hailcast_opt`,
  `afwa_*_opt`, `nwp_diagnostics` and their knobs) become the MPAS suite
  route's `&diagnostics`. A `--physics-namelist` holding only
  `&diagnostics` keeps the default MPAS suite, from `woof hex forecast`
  and from `woof hex regional --forecast-arg`. The WOOF column route
  refuses `&diagnostics` by name and says how to fix the request.
  WRF's add-on options that stack on any suite (`slope_rad`,
  `topo_shading`, `shadlen`, `ra_sw_eclipse`, `ghg_input`, `swint_opt`,
  `couple_farms`, `aer_opt` and its `aer_*` knobs, `solar_tsi_opt`,
  `solar_tsi_source`, `solar_tsi_mode`; not `alb_sol`, which needs
  `config_sfc_albedo`) also keep the default MPAS suite: `--physics slope_rad=1`
  alone runs that suite with it, and beside any other physics choice
  nothing changes;
- the go hex route also passes the forecast door's opt-ins through, each
  read by the door's own code before anything is built, so its refusals
  arrive in the door's words: the `[nudging]` table (or `[spectral_nudging]`,
  and go's `--nudging off|grid|spectral`) becomes `--nudging`;
  `[wrf_hydro]` (go's `--wrf-hydro*` flags win over it) becomes
  `--wrf-hydro*`, writing to `wrf_hydro_output` in the go folder unless
  `output_dir` says otherwise; `use_adaptive_time_step` with WRF's
  `target_cfl`, `target_hcfl`, `max_step_increase_pct` and the
  `starting/max/min_time_step` pairs becomes `--adaptive-timestep on` and its
  `--adaptive-*` flags (WRF's -1 takes hex's defaults from the mesh row's
  step; `step_to_output_time = false` is refused); `w_damping`/`w_crit_cfl`
  and `inflow_perturbation` with its seed, scale and faces become the door's
  flags of the same names; `spp_pbl` (and `spp_conv`, `spp_lsm`) becomes
  `--physics spp_*=1` beside physics selectors (the WOOF column route), else
  the MPAS suite route's `&spp` group. A `--physics-namelist` holding only
  `&diagnostics` and `&spp` keeps the default MPAS suite. A region given
  `--forecast-arg=--nudging=F` without `--nudging-analysis` nudges toward
  its own boundary series (WRF's wrffdda comes from the same met_em as
  wrfbdy): the forecast stage hands the door the boundary frames at the
  start and every `gfdda_interval_m` through the window, whose
  `lbc_theta`, `lbc_qv` and `lbc_u` cover the whole mesh. A
  `gfdda_interval_m` that is not a whole number of boundary steps, a minute
  start, and a window past the series are refused by name. A go TOML that
  writes none of these makes the regional command it always made;
- surface inputs on the generic column seam: CLM lake, SLUCM urban on
  per-cell fractions, WUDAPT LCZ classes, Noah and RUC mosaic, Pleim-Xiu
  and the slab with their soil inits, irrigation and `topo_wind = 1`
  ([docs/ruc-mosaic-and-clm-lake.md](../ruc-mosaic-and-clm-lake.md)).
  `topo_wind = 1` forms WRF's terrain Laplacian from the mesh's own
  neighbours (`cellsOnCell`), which is WRF's 5-point form on a quad
  neighbourhood. It is not recommended on the 120 km globe: WRF's
  -30 m cut-off removes the surface drag in 32 % of land cells there,
  and against WIS2 stations it raised the 10 m wind bias by 0.5 m/s.
  The seam warns above 4 km
  ([TERRAIN-DRAG.md](TERRAIN-DRAG.md)).
  `slope_rad = 1` on the WOOF column route builds SLOPE and SLP_AZI from
  the least-squares terrain plane through each cell's mesh neighbours, in
  place of WRF's grid-axis centred differences (`woof/hex/slope_statics.py`
  documents the difference); spherical meshes only. `topo_shading = 1`
  runs WRF's sun and shadow test along the sun azimuth over the mesh,
  sampling the terrain every mean neighbour spacing up to `shadlen` by
  linear interpolation on the Voronoi cells' Delaunay triangles
  (`woof/hex/topo_shading.py`); on a plane its mask is WRF's, on real
  terrain it samples different points of the same surface.
  The MPAS suite route takes the same three WRF options as
  `--physics slope_rad=1` (and `topo_shading=1`, `shadlen=METRES`), off by
  default; MPAS v8.4.2 has no such option, and the run's receipt names them
  under `topo_shortwave` as WRF options. They reuse the mesh fit, the mesh
  shadow march and WRF's kernels above
  (`woof/hex/mpasphys/topo_shortwave_v842.py`): on each shortwave step,
  after the radiation slots, the call's diffuse fraction (RRTMG's surface
  diffuse flux), sun and shadow are held; `swdnb` and `gsw` take the slope
  flux around the land surface, sea ice and the CLM lake service, and the
  flat flux returns after them, so history keeps it. MPAS's ocean mixed
  layer (and the PWP columns in its slot) reads the slope flux too, as
  WRF's ocean driver runs inside the same bracket (WRF 4.8.1
  `module_surface_driver.F`); MPAS calls it before the land surface, so it
  gets a bracket of its own. The RRTMG shortwave, a longwave scheme and a
  land surface are required. Limited-area meshes run on one card, with
  the march ending at the cut as on the column route. A checkpoint
  (`--checkpoint-hours`, the continuation beside a correct-mode native
  restart file) carries the held call, and a split run is bit for bit the straight run; a resume that
  adds, drops or changes `slope_rad`/`topo_shading`/`shadlen` is refused
  by name. An exact-mode native restart (no continuation), moving regions
  and runs split across ranks or LTS classes are refused by name;
- CCPP TKE-EDMF on the column seam;
- diagnostics: `nwp_diagnostics` maxima, `p_lev`/`z_lev` levels, `tslist`
  station series, `prec_acc_dt` windows and `acc_phy_tend`, AFWA
  (some radar/VIL/visibility options are refused; icing only through the
  non-WRF opt-in `config_afwa_icing_thompson_aerosols`, which runs WRF's
  droplet-number icing on `mp_thompson_aerosols`' `nc` and is marked
  non-WRF in the receipt; turbulence with a WOOF mesh deformation), CLWRF, and
  RASM and surface-energy reductions. `afwa_ptype` takes the cloud top
  on its evident intent in correct mode (correction FQ18, skippable) and
  on WRF's literal operator precedence in exact mode; the module
  documents the difference;
- severe weather on the MPAS v8.4.2 suite route (R2): lightning
  (`lightning_option = 1, 2, 3, 11`, flash counts, rates and LPI; PR92 on
  Thompson and WSM6, option 11 on Grell-Freitas' deep-cloud top) and
  HAILCAST. The WOOF column route (R1) refuses `hailcast_opt`,
  `nwp_diagnostics`, `gsd_diagnostics` and `afwa_diag_opt` by name and
  points at R2, because R1 never runs WRF's end-of-step diagnostics;
- lightning on the WOOF column route (R1), opt-in (`--physics
  lightning_option=1|2|3` with WRF's `lightning_dt`,
  `lightning_start_seconds`, `flashrate_factor`, `iccg_method`,
  `iccg_prescribed_num/den` and `cellcount_method`;
  `woof/hex/arwen_lightning.py`). After each committed step that WRF's
  activation clock makes due, the driver's end state goes through WRF's
  own launcher, one mesh cell per WRF column, as on R2. Options 1 and 2
  read the step's 10 cm reflectivity, which the microphysics forms on
  those steps only. The flash counts, the last activation's rates and LPI
  are written to every R1 history frame under WRF's names and units.
  Refused by name: option 11 (the column seam returns no Grell-Freitas
  deep-cloud top, so it runs on R2 only), `cldtop_adjustment`,
  `iccg_method = 4`, same-host ranks, local time stepping, the adaptive
  time step, and `--restart-from`/`--checkpoint-hours` (the R1
  checkpoint does not carry the counts or the activation clock). Off,
  the history is bitwise unchanged on CUDA and Metal;
  `woof hex products` draws these, the AFWA fields and the PSD hail sizes
  whenever a run writes them (HAILCAST and PSD hail on the renderer's hail
  maps; lightning and AFWA as plain field maps with generic colour scales),
  plus the -10 C reflectivity maximum (`REFDM10C_MAX`: the WRF route's gsd
  kernel on mesh columns, written when a stream asks for it) and the 0-2 and
  0-1 km maximum relative vertical vorticity (`REL_VORT_MAX`,
  `REL_VORT_MAX01`: WRF's fold on MPAS's kite-averaged cell vorticity, not
  WRF's grid stencil, so graded against an analytic vortex rather than word
  for word),
  beside the regional severe set (MLCAPE, SRH, shear, EHI, STP, lightning
  threat, gust);
- surface analysis nudging (`grid_sfdda = 1`, `--nudging-surface-analysis`)
  on the MPAS v8.4.2 suite route (opt-in, one card): WRF's SFDDAGD kernels
  on the cells, from files on the mesh carrying `u10`, `v10`, `th2m`, `q2`
  and optionally `odis`; FASDAS (`grid_sfdda = 2`) is refused. Over thick
  sea ice correct mode goes beyond WRF (FQ36,
  [declared-divergences.md](../../components/hex/docs/declared-divergences.md)
  section 6);
- `aer_opt = 1, 2`, `w_damping`, grid and spectral analysis nudging, and
  WRF observation nudging (`obs_nudge_opt = 1`, `--obs-nudging`), with
  WRF's weights and great-circle radii found through a cell KD-tree.
  Observation nudging runs on CUDA, Metal and the CPU backend, on WRF grids
  (`woof/fddaobs`) as well as here, on both the WOOF column route and the MPAS
  v8.4.2 suite route (R2, one card; hex checkpoints resume it, a native MPAS
  restart file alone does not), which reads WRF's PBL
  and surface-layer inputs from the suite's own fields. Grid, spectral and
  surface analysis nudging run on Metal and on the CPU backend as well as on
  CUDA, on WRF grids and on the hex mesh;
- WRF's solar eclipse and CAMtr greenhouse gases on the MPAS v8.4.2 suite
  route's RRTMG (R2, opt-in, `woof.hex.mpasphys.wrf_radiation_v842`):
  `--physics ra_sw_eclipse=1` sets each column's solar input to
  `solcon * (1 - obscur)` with WRF 4.6.1's Besselian obscuration at WRF's
  hour, and `--physics ghg_input=1` runs WRF's CAMtr CO2, N2O, CH4 and
  CFC-11/12 at the call's year and day. MPAS-A has neither, so the route's
  default (no eclipse, MPAS's fixed gases) is unchanged; `ghg_input = 0`
  (WRF's year-curve gases), either key in an MPAS namelist, a non-RRTMG or
  CPU radiation slot, and the eclipse beside FARMS, swint or couple_farms
  are refused by name. With `ra_sw_eclipse=1` every history frame also
  carries WRF's eclipse fields (WRF 4.8.1 Registry package `eclipsescheme`):
  `ECMASK` (integer), `ECOBSC`, `ELON_TRACK` and `ELAT_TRACK`, with WRF's
  units and description text, the last shortwave call's words (ECOBSC is
  the obscuration that call used, word for word); one-card hex checkpoints
  carry them, as WRF's restart does; same-host ranks do not write them;
- stochastic physics: SPP (`spp_conv`, `spp_pbl`, `spp_lsm`) on the WOOF
  column route, and `spp_pbl` on the MPAS v8.4.2 suite route (R2, opt-in
  `&spp config_spp_pbl`, `--physics config_spp_pbl=true`), which switches
  on the stochastic branches MPAS's MYNN PBL and MYNN surface layer already
  carry with the column route's pattern (`spp_conv`/`spp_lsm` refused there
  by name: MPAS's schemes have no SPP consumer), and `spp_lsm` on the RRFS
  fork route in correct mode (`&spp config_spp_lsm`, RUC's hydraulic
  operator); WRF-Solar EPS (`multi_perturb`) on regional meshes, and
  WRF's inflow perturbation on the regional relax rings
  (`woof hex forecast --inflow-perturbation`, which takes its depth from
  the run's own boundary-layer height since hex has no parent model).
  `--w-damping` and `--inflow-perturbation` run on both the WOOF column
  route and the MPAS v8.4.2 suite route (R2), where the depth is the
  suite's `hpbl`;
- WRF-Solar MAD-WRF's hydrometeor tracers (`madwrf_opt = 2`) on the MPAS
  v8.4.2 suite route (R2, one card, global or limited-area mesh, CUDA or Metal; opt-in `&madwrf
  config_madwrf_opt = 2`, or `--physics config_madwrf_opt=2`). `tr_qc`, `tr_qi`
  and `tr_qs` are rows after the Registry scalars that ride MPAS's scalar
  transport. They start as the forecast's qc/qi/qs, which come from the first
  guess when it carries them. While the run is younger than
  `config_madwrf_dt_nudge` minutes, the WRF route's `Cloud_tracer_nudge`
  kernel relaxes qc/qi/qs toward them before each microphysics call. With
  `config_tracer_pblmix = 1` (WRF's default), right after each PBL call
  the WRF route's tracer `diff4d` (WRF's post-PBL tracer mixing) mixes the
  tracer rows with the PBL's exchange coefficient (`kzh`), on the PBL's
  `dz_p`, `rho_p` and step. The rates are held between PBL calls and enter
  the tracer rows' sources as MPAS couples a PBL moisture rate
  (`rate * rho_zz`). `config_tracer_pblmix = 0` leaves the tracers
  advected only. Each history frame carries the tracers. This route's own
  checkpoints (`--checkpoint-hours`, `--restart-from`) carry the tracer
  rows, the nudge clock and the held PBL rates, so a split run equals the
  straight run word for word; a resume that drops, adds or changes `&madwrf`
  is refused by name. On a limited-area mesh the tracer rows take WRF's rule
  for a tracer without boundary data (WRF's real.exe writes none): under
  specified boundaries WRF 4.8.1 applies `flow_dep_bdy` to every tracer after
  each RK scalar update (`dyn_em/solve_em.F`), outflow copying the first
  point inside the specified zone and inflow setting 0. On the mesh that is
  the `--undriven-species-boundary wrf-flow-dependent` rule on MPAS's
  specified rings 6-7, bound for the tracer rows whatever that flag says;
  the relaxation rings take nothing, as WRF relaxes no tracer on an outer
  domain. The nudge skips the specified rings as WRF's skips its specified
  zone, and after each step's transport the tracer rows take MPAS's
  post-transport clamp (negative words to 0), as native MPAS clamps every
  scalar it transports; without it the undershoot next to the boundary
  left them negative in the outer rings. A global run is unchanged word for word. Refused by name:
  `madwrf_opt = 1` (needs `mp_physics = 96`), `madwrf_cldinit` (metgrid's
  cloud observations), `tracer_pblmix = 1` with no PBL scheme, Kessler or
  no microphysics, a limited-area fork-dycore row, and multi-card, moving-region, native
  MPAS restart, local-time-stepping, chemistry, LES, SPPT/SKEB, IAU, nudging and
  runs on a backend without a GPU device (host);
- WRF diffusion and advection settings (`diff_opt`, `khdif`, `kvdif`,
  `c_s`, `mix_full_fields` and the `*_adv_order` options) pass on hex
  only where MPAS-A runs the same operator (`diff_opt=0` with
  `--horiz-mixing off`, `v_mom_adv_order=3`, `mix_full_fields=true`,
  `khdif=0`, `kvdif=0`). Every other value is refused with the reason
  the two operators differ and MPAS's own option for it;
- WRF's flow-dependent specified zone for the microphysics species a
  regional boundary stream does not drive (`woof hex forecast
  --undriven-species-boundary wrf-flow-dependent`: outflow copies the
  first cell inside the zone, inflow sets 0, or `ccn_conc` for the CCN
  number). The default, `free`, keeps MPAS's behaviour: on the WOOF
  column route those species get no boundary step, and on the MPAS
  v8.4.2 suite route (R2) they are driven from the boundary pool's
  allocated values. R2 carries the rule on one card when the flag is
  given (correct mode and `--quirk-corrections all` leave R2 native): it
  then drives only the species the boundary files hold;
- extra-species microphysics on regional hex runs: CAM-MG, Morrison and
  Morrison-aerosol, NSSL-2, Milbrandt-Yau, P3 (mp 50-53), NTU, ISHMAEL,
  UDM, WDM6, Goddard 4-ice, Ferrier-Aligo with advected rime (mp 15)
  and Fast-SBM run in the hex option matrix on
  CUDA and Metal (`components/hex/evidence/option-matrix.json`).
  Fast-SBM history frames carry the allocated reflectivity default,
  because WRF's Fast-SBM writes no `REFL_10CM`. ISHMAEL needs its WRF
  tables staged first (`woof fetch-tables --ishmael`);
- `woof resume` and `woof branch` for hex runs
  ([docs/branch-from-checkpoint.md](../branch-from-checkpoint.md));
- GRIB2 and Earth2 export ([docs/grib2-export.md](../grib2-export.md));
- a terrain hook (`--terrain-source`, `[static.highres]`);
- variable-resolution regional meshes: `woof hex regional` grades the cut
  over several doublings (`--ring-factor`, `--transition-factor`,
  `--cull-pad-scale`, e.g. a 3 km core to 20 km) or refines it by a
  `woof hex density` raster (`--density-raster`, e.g. steep terrain).
  `tools/hex_varres.py` holds the variable-resolution test and bench
  cases (graded, terrain-driven and a global 120-30 km mesh) and the
  transition-band diagnostics. The step is set by the smallest cell, so
  a graded mesh costs about what its finest cells cost;
- TKE that a boundary layer transports itself now reaches the hex dynamics:
  EEPS (`bl_pbl_physics = 16`) and MYNN with `bl_mynn_tkeadvect = true`.
  Both write it on the model state, which WRF's dynamics then transports.
  Hex's physics works on a copy, and the change was not handed back, so
  the transported TKE stayed at zero and the scheme started again from it
  every step. MYNN's option has therefore weakened the mixing on hex
  instead of adding transport in every release since 1.1.0, the first
  that had it there, and EEPS has mixed too little on hex since it
  arrived in 1.1.6. The fields K-epsilon-theta2 (`17`) carries reach the
  dynamics too; its mixing does not read them. In a test of eight columns over 20
  one-minute steps the exchange coefficient was 17 times (EEPS) and 9
  times (MYNN) too small. The WRF route and MYNN's default (`false`) are
  not affected. A column-route checkpoint made by an earlier build is
  refused, as after any change to the physics seam;
- an option matrix that runs generic-seam column options through a real
  hex forecast on CUDA and Metal. Every row runs, is refused by name
  with its reason, or records its failure: GFDL-Eta on the 149-level case (nominal eta), MAD-WRF
  (species row) and any shortwave-only or radiation-off run with Noah-MP
  (no GLW source). On the 149-level case the CUDA rows for WSM3, WSM5,
  WSM7, WDM5, WDM7, BouLac, QNSE (PBL and surface layer), Multiscale
  Kain-Fritsch and Fu-Liou-Gu now run within the baseline's budget
  tolerances, since each admits 256 levels (compile-time tiers or
  runtime-sized workspaces; words at the old level counts unchanged,
  `tests/test_cu_kfcup_mskf_256_levels_gpu.py` and each family's
  256-level test). KF-CuP's recorded CUDA stop on that case (negative
  accumulated `rainc`, a binary32 rounding in the capped downdraft) is
  fixed by `kf_capped_downdraft_rain_floor`: a 5 km, 149-level summer
  case with it runs its hour on CUDA with KF-CuP called every step and
  no negative `rainc`. A generic-seam microphysics that reads coefficient
  tables (mp38's hail and mp28 sets, ISHMAEL's, and the families
  `woof.tables` lists) has them staged or is refused by name at the
  forecast door, not inside the first step.
  The first file's case (5,069 cells) no longer exists, so its stale
  entries were re-run on the 149-level summer case below, each marked
  with that `case` and graded against that case's baseline on the same
  backend (`refresh` in the file; `replaced` keeps the old entry). On
  Metal, WSM3, WSM5, WSM7, WDM5, WDM7, BouLac, QNSE (PBL and surface
  layer), KF-CuP, Multiscale Kain-Fritsch, Fu-Liou-Gu, Grell-Freitas,
  mp38, Eta (mp95), MAD-WRF (mp96) and `topo_wind=1` now run within the
  baseline's budget tolerances, where the old entries were refused at
  80 or 128 levels or by the pre-sync Grell-Freitas. On CUDA, KF-CuP,
  mp38 (its hail set staged with `woof fetch-tables --schemes
  thompson38`), Eta and MAD-WRF run, and the RUC, `topo_wind=1` and
  SLUCM entries are the summer file's. CAM radiation (`ra_lw_physics`/`ra_sw_physics = 3`), refused on
  Metal by name in that refresh, now runs there: the fast image's
  absorption workers keep the column header in their workspace slot on
  Metal (`woof/backend/metal/workarounds.py`, the same operations), and
  a one-hour `arwen_mpas_column` forecast on x1.2562 with CAM runs on
  Metal and on CUDA. In the default numerics its words through the
  production radiation object are within 0.015 W/m2 and 0.015 K/day of
  CUDA's words without multiply-add contraction (0.08 W/m2 with it).
  Strict numerics runs on Metal too, with CUDA's words: where liquid and
  ice clouds shared a column, Apple's shader compiler read the out-of-line
  `cldovrlap_`'s `logical cld_layer__[36] = {}` as its zero initializer
  after the loop that filled it, so the column kept one maximum-overlap
  region instead of two and its shortwave put 40 to 65 W/m2 more on the
  ground than CUDA's. The translator now follows every function-local
  array of more than 32 elements declared with an initializer with
  `__woof_forget(name);` (one byte stored back at an index the compiler
  cannot know; no word changes), and the overcast sweep of
  `tests/test_cam_resonant_layer_gpu.py` (1 x 256 columns) gives CUDA's
  strict words on Metal exactly.
  SLUCM stops at the first step on both backends with
  WRF's own canopy error (see below). Slab and Pleim-Xiu, run on inits
  with their own soil levels (`option-matrix-summer-soil.json`), run
  their hour on both backends, ungraded because the baseline has no
  run on those inits. Land off, the surface-layer off and ideal-SCM rows
  and SSiB stay refused by name for the case's four soil levels.
  On the variable-resolution case (`tools/hex_varres.py edi-vr`, a 3 km
  core graded to 20 km, 55 levels, 1 h) every row now has a CUDA and a
  Metal entry (`components/hex/evidence/option-matrix-varres.json`): 21
  rows run on both within the baseline's budget tolerances, KF-CuP among
  them with no negative `rainc` (the capped-downdraft floor), and the
  hail-aware Thompson (mp38) on its staged tables. CAM radiation runs on
  CUDA and is refused on Metal. Land off, the surface-layer off and
  ideal-SCM rows, MAD-WRF, Eta (mp95), Dudhia and GSFC shortwave-only
  and radiation off are refused by name on both, as is slab land on the
  case's four soil levels. The land schemes that integrate other soil
  levels run on their own init (`option-matrix-varres-soil.json`): slab
  (5) and RUC (9) run on both backends, ungraded because the baseline
  has no run on that init; Pleim-Xiu (no `landusef` in the surface
  statics) and SSiB (3 levels) are refused by name.
  A third file (`option-matrix-summer.json`) has the CUDA rows again on a
  5 km, 149-level summer convection case (3,531 cells, 1 h). 94 of its 105
  rows run within the baseline's budget tolerances, 10 are refused by name and one stops. New against the first file:
  KF-CuP, RUC (on the case's four soil levels) and mp38 run.
  Five rows were run later and are compared with their own baseline run (`later_baseline` in the file): `pbl.eeps`, which
  stopped with non-finite fields after 34 minutes until its transported TKE went back to the dynamics (see above);
  Rcongen (mp29), with its coefficient table; `drag.gsl`; `topo_wind.jimenez`; and `urban.slucm`, which
  stops at the first step with WRF's own error, because this case's lowest layer is too thin for the
  city's displacement height and roughness.
  Eta (mp95) and MAD-WRF (mp96) are left out: they were refused when the
  file was made and are admitted since. Slab and Pleim-Xiu
  are refused there, for the soil levels. Run separately on their own soil levels (not in the file), both
  put far too much water into the air: over the hour, water in the air
  plus rain rose by 0.8 mm (slab) and 1.5 mm (Pleim-Xiu) more than with
  the baseline's Noah-MP. (An earlier version of this page said they evaporate 47 and
  38 times what Noah-MP does. That was wrong: the matrix took the mean of
  the first and last frame's flux, and the first step's is far too
  large.) The cause was their moisture availability, 1 (a wet surface) in
  every cell. Each cell now takes its land type's own value
  from LANDUSE.TBL, as on the WRF route; see "Land-type moisture for slab
  and Pleim-Xiu on hex" below.
  Their failure of the matrix's water budget came from that estimate too.
  The matrix now sums evaporation over every step. No row in the evidence
  files had failed on water, so no verdict there turns into a pass;
  the published water residuals still hold the old estimate, and rows are
  only compared with a baseline counted the same way.
  Eta (mp95, species row qv, qt) and MAD-WRF (mp96, qv, qc, qi, qs) are
  no longer refused for their species row, which the recorded rows above
  predate. A row that does not begin qv, qc, qr reads the init species it
  has a slot for (qv; qv and qc) and starts the rest at zero when the init
  carries none of them, as WRF does; a partly carried row is still refused.
  Neither scheme writes a reflectivity in WRF, so their history frames
  carry the allocated zero `refl10cm`. On a 2,562-cell global case (55
  levels, 1 h, CUDA) both run, and a resume from the 30 min checkpoint
  matches the straight run word for word. MAD-WRF runs under Grell-Freitas
  and Kain-Fritsch convection too, on this route and on the WRF route, with
  WRF's KF contract for its package (qi and qs separate, no qr: KF folds its
  rain into qc).
  WRF-Solar's MAD-WRF options run as WRF runs them (`--physics madwrf_opt=1
  --physics use_mp_re=0`, WRF's `mp_physics = 96` rule; `--physics
  madwrf_opt=2`, opt-in). Under `madwrf_opt = 2` the engine's `tr_qc`,
  `tr_qi` and `tr_qs` ride the species row, start equal to the starting qc,
  qi and qs (real.exe's `Init_madwrf_tracers`, on the init the door
  augments), and the column seam calls the WRF route's `Cloud_tracer_nudge`
  before each step's microphysics while the run is younger than
  `madwrf_dt_nudge` minutes (the WRF route's kernel; Metal runs it through
  woof's translator, as it runs the WRF route's). `madwrf_cldinit = 1`, and `madwrf_opt = 2`
  on a limited-area mesh, are refused by name.

Limits: the MPAS v8.4.2 suite route (R2) takes a subset of these, and
refuses the rest by name. WRF's adaptive time step (`--adaptive-timestep`)
runs on the WOOF column route (R1) and, opt-in, on the MPAS v8.4.2 suite
route (R2, one card, cold start). On R2 each step re-binds every holder
of the step (the dycore, the native physics scalars, the welded physics
slots and the native clock), and the clock lands on the physics periods
and the stream intervals. Held at a fixed step, the R2 adaptive run
matches the fixed-step run bitwise. A `config_conv_interval` rings on
model time under the adaptive step: the clock lands on each interval, `n_cu`
is derived from the live step each step, and the Kain-Fritsch kernel, which
also tests `n_cu` against the step number, runs on the alarm's call alone
(a fixed step is unchanged). R2 refuses these by name: IAU, a named MPAS library, moving regions, restarts and
checkpoints, and every attachment or diagnostic that reads the step once
at setup (the accumulation, reduction, AFWA, lightning, HAILCAST and
space-weather diagnostics, LES, chemistry, nudging and others). Both
routes refuse it with `--nudging`.
Accuracy against source WRF and MPAS over day-long runs is not
yet measured, and several options have unit and oracle evidence but no
live forecast yet.

### SMS-3DTKE (`km_opt = 5`) on the hex mesh (opt-in, non-MPAS)

MPAS-A v8.4.2 has no SMS-3DTKE, so on hex this is a woof extension. It runs
in correct mode only and is labelled non-MPAS in the receipt and the
`les_model=` history label. Exact mode refuses it by name. It follows WRF
4.8.1's closure, with 4.7.1 selectable. `docs/hex-km5.md` maps each WRF
routine to an MPAS mesh operator.

To select it:
- WOOF-ArWen route: `woof hex forecast --physics km_opt=5 --pbl off`, or
  `--physics-suite arwen_* --les-model sms_3dtke --pbl off`;
- MPAS suite route: a `--physics-namelist` with `&nhyd_model config_les_model
  = 'sms_3dtke'` and `&physics config_pbl_scheme = 'off'` (and cumulus and
  GWDO off, which read the PBL scheme's fields). That route refuses
  `--les-model` and `--pbl off`, which it never read.

Its PBL height and top level are written to history as `hpbl`/`kpbl` (MPAS
suite route) or `pblh`/`kpbl` (ArWen route); `kpbl` is the one-based level, as
PBL schemes write it. On the MPAS suite route they are written every step, so
the next step's surface layer reads this PBL height, as WRF's sfclay reads
km_opt = 5's. Runs without SMS-3DTKE are unchanged.

It runs in the resident LES frame at RK stage 1 (`woof/hex/sms3dtke_frame.py`):
- MPAS's u and w dissipation carry the horizontal stress with Kmh;
- WRF's implicit vertical solves handle u, w, theta_m, vapour, the mixed
  species and TKE;
- scalars diffuse horizontally with 3 Kmh, and TKE with 2 Kmh.

The device operators are `woof/hex/sms3dtke_hex.py` and
`woof/core/kernels/km5_hex.cu`. They reuse the WRF route's own column kernels
(nonlocal flux, BouLac and mesoscale lengths).

Evidence so far:
- On horizontally uniform columns they match WRF's km5 kernels to float32
  rounding.
- The deformation matches the host LES authority, and the slope is exact on a
  regular hexagon.
- The solves conserve the column and stay bounded.
- Frame tests, with MPAS's own dissipation routines stubbed, check that K
  reaches the frame, TKE is clamped to [0, tke_upper_bound], unmixed scalars
  and padding are untouched, a vertically uniform scalar conserves under the
  horizontal diffusion, and scalar and TKE tendencies are formed at dynamics
  substep 1 and held, as MPAS LES forms them.
- A dry convective boundary layer against the WRF route
  (`woof/verify/cases/hex_km5_cbl.py`; hex on a small sphere, WRF on a
  periodic grid, the same sounding and prescribed surface, 2 h at dx 4 km and
  1 km). The horizontal means agree: theta within 0.012 K below 2 km, PBL
  height within 1.1 m (about 905 m), TKE and K maxima within 1 %. Over 2 h,
  hex gains 1.8-2.0 % less integrated heat than WRF; that gap is not
  resolved. The flux alone gives 620 K m; hex gains 616 K m and WRF 627 K m.
  The numbers are in `docs/hex-km5.md`, item 4.
- 1 h forecasts on x1.2562 through the door (CUDA, aero, 2026-12-24), with
  the frame built by its real constructor. Both the MPAS suite route and the
  ArWen column route completed; the runs are recorded in #1850 and #1852.
  TKE stayed finite and non-negative.

Refused: exact mode, a running PBL scheme, `--les-surface specified` and its
flux and drag flags (the closure reads ust, hfx, qfx, br, rmol and wspd from
the run's surface layer), and partitioned (halo) runs. `--les-surface none`
and `varying` are accepted and mean the same here. Scalars are always mixed;
`config_mix_scalars` is not read.

Not yet shown:
- a forecast run through the door, the ArWen driver or the MPAS suite runtime
  (the frame's construction and those hooks are not exercised by a test);
- a comparison with the WRF route on real-data or sloped meshes.

### Hex initial and boundary conditions from AIFS archives (opt-in)

`woof hex intermediate --source aifs-dynamical` (AIFS Single) and
`--source aifs-ens-dynamical --member N` (AIFS ENS, 0 control, 1-50) write the WPS
intermediates `woof hex init` and `woof hex lbc` read, for a global or a regional
run, from dynamical.org's virtual Icechunk archives of ECMWF's open data
(CC BY 4.0, 0.25 degree, runs every 6 h from 2024-04, 6-hourly steps to 360 h).
No GRIB is fetched or staged; the store is read anonymously and decoded on read,
which needs the `gribberish` codec (`pip install 'gribberish>=1.13'`, not a default
dependency; absent, the door refuses and says so). With no box the whole globe is
written; `--mesh-grid`, `--from-plan`, `--cull-region` or `--point` crop the
source grid to the box plus a 3-cell halo. No regridding.

Mapping to the hex state: 13 pressure levels 1000-50 hPa of temperature, height,
specific humidity (use `--use-spechumd yes`) and wind (10 hPa has no humidity and is
dropped); 2 m temperature and relative humidity (from the 2 m dew point), 10 m wind,
surface and sea-level pressure, skin temperature, orography, the land mask (land
fraction at 0.5), and two soil layers (`--nfgsoillevels 2`). The door prints the
`init`/`lbc` switches. What the archive lacks: snow depth (written as a bare-ground
`SNOW` = 0; snow-cover fraction is not converted), sea-ice cover (the init's own
default), and hydrometeors (a dry-condensate start); soil moisture over water is
NaN and is filled with the land mean of the window, which the init masks by land.
The receipt (`intermediate-receipt.json`) and the command's output carry the CC BY
attribution (ECMWF AIFS data processed by dynamical.org), the licence, the store
snapshot id, the member, the dropped levels and each fill. AIFS run on demand
through Earth2Studio stays the `earth2-aifs*` rows; AIFS open-data GRIB stays
`--source aifs`. A new opt-in source only: no default changes.

### RRFS-producer init corrections (FQ34, IN8)

The hrrrv5 / RRFS init (`woof hex init --physics-suite hrrrv5`, and every
`woof hex regional` start on a producer suite) takes `--physics-mode
correct|exact` (default `correct`; regional forwards
`--forecast-arg=--physics-mode`). The init provenance records `physics_mode`
and `corrections`; the case-7 job carries `physics_mode`, and a job that does
not name it runs exact, so replays of the fork stay word-exact.
- FQ34, the RUC soil moisture from a four-layer first guess (IFS, GFS). The
  fork's rescale (initialize_real.F:744-747) sums `smtotr = smtotn +
  smois(i)*dzs(i)` without reading `smtotr`. Its "RUC bucket" is therefore
  the Noah bucket plus the eighth layer's water, and every RUC layer starts
  drier than its source. Correct mode sums the RUC column, as the fork's
  comments and its own recomputation two lines later do. DEFAULT RESULT
  CHANGE: on the 9 Feb 2026 Northern Cape start (IFS 00Z), the land-mean RUC
  soil moisture goes from 0.098 to 0.123 (IFS 0.133), and the no-DA 00Z
  forecast scored 12-18Z against MTG goes from FSS 0.133 to 0.222 (FCI BT <=
  235 K, 31 km) and from 0.416 to 0.491 (LI flashes, 35 km). Exact mode keeps
  the fork's numbers. An RDA run meant to reproduce upstream WOOF-RDA 1.2.4
  builds its init with `--forecast-arg=--physics-mode=exact`.
- IN8, the first guess's surface level in the vertical interpolation (init,
  case 7, and boundaries, case 9). The fork sorts the surface level into the
  isobaric column and interpolates through levels IFS and GFS extrapolate
  below their ground. Correct mode does what WRF's real.exe does: the surface
  level sits at the source ground + 2 m (T, RH, q) or + 10 m (winds), and
  isobaric levels at or below it are dropped. IFS has no 2 m specific
  humidity, so the surface q comes from 2 m temperature and humidity (with
  surface pressure, or for boundaries the pressure interpolated in log p to
  the source ground). Pressure and the height diagnostic keep the fork's
  column. DEFAULT RESULT CHANGE: on the 9 Feb 2026 start (00Z, a night
  inversion) the lowest three levels start about 1 K cooler and 0.6 g/kg
  moister on average, winds change by up to 14.5 m/s (mean 0.45). The no-DA
  00Z forecast scored 12-18Z goes from FSS 0.222 to 0.303 (FCI BT <= 235 K,
  31 km) and from 0.491 to 0.479 (LI flashes, 35 km).
  Exact mode keeps the fork's numbers.

### Hex `2d_fixed` momentum viscosity (FQ30, correct mode)

MPAS-A v8.4.2 reads `config_h_mom_eddy_visc2` and never uses it. Under
`config_horiz_mixing = '2d_fixed'` it fills `eddy_visc_horz` with
`config_h_theta_eddy_visc2` (`mpas_atm_time_integration.F:6354-6366`), and
`u_dissipation_3d` and `w_dissipation_3d` mix momentum with that field. The
RRFS fork at 1d6e370e does the same. So the momentum value the Registry
documents ("eddy viscosity for horizontal diffusion of momentum") has no
effect, and a run that sets only the momentum value mixes nothing.
- Correct mode (the default) mixes u and w at `config_h_mom_eddy_visc2`,
  under the same CAM upper-level floor. Theta and the scalars keep
  `config_h_theta_eddy_visc2`.
- Exact mode, or `--physics-correct-skip FQ30`, keeps MPAS's arithmetic word
  for word.
- Where the correction acts: only on the RRFS fork dycore
  (`mpas-v8.3.1-noaa`, the `mpasphys_rrfs` row), the one hex dycore that
  runs nonzero fixed coefficients. The MPAS-A and NOAA v8.4.1 dycores refuse
  them by name.
- When words change: only for runs that choose `2d_fixed` and set the two
  values differently. Every default run uses `2d_smagorinsky` with both
  values 0, so its words do not change.
- The forecast receipt names the correction as `correct_mode_dycore:
  ["FQ30"]`.

### RRFS-producer smoke and dust from GEFS-Aerosols (opt-in)

The RRFS init and boundaries (`woof hex init --physics-suite hrrrv5` and
`woof hex lbc --physics-suite hrrrv5`, including its lead stream) take
`--aerosol-inputs gefs-aerosols`, and so do `woof hex regional` and
`woof hex country`, which pass it to their producer init and boundary steps
(and refuse it on a suite with no init producer, a region cut from a parent
run, or a country row with no regional geometry, where nothing would read
it; a regional rerun does not reuse an init or boundary series made with
another choice). It turns the producer's smoke and dust on
in case 7 and case 9 and reads them as ufs-community/MPAS-Model 85a3243e
(pull request 320) does, from fields in the same intermediates as the
meteorology (kg/kg, on its levels):
- fine smoke = SMKF + SULPH + OMHO + OMHI + BCHO + BCHI, each floored at zero;
- fine dust = DUST1 + 0.286 DUST2, coarse dust = 0.714 DUST2 + DUST3 + DUST4
  + DUST5 (the five GOCART bins, 0.2-2, 2-3.6, 3.6-6, 6-12 and 12-20 um),
  replacing DSTF/DSTC;
- with `config_anthro_scheme` on in a job, UNSF becomes unspc_fine and
  lbc_unspc_fine (the job switch `anthro`; the door does not set it).

The worker refuses an intermediate without DUST1..DUST5. The fork would set
the dust to zero there, because its five bin arrays exist (zeroed) whenever
dust is on and overwrite an RRFS-A start's DSTF/DSTC. Without the flag (the
default), or with `rrfs-a`, every init and boundary job is what it was: the
producer pins (44c0849, 1d6e370e) run with no smoke or dust. The receipt
records `aerosol_inputs` only when the flag is given.

Every word of the smoke, dust and unspc_fine columns, case 7 and case 9,
equals the fork's own lines (mpas_init_atm_cases.F:7519-7600 and
9026-9176 at 85a3243e, with its vertical_interp and mpas_quicksort),
compiled unchanged with the fork's gfortran flags
(tools/rustwx/crates/rw-mpas/tests/gefs_aerosol_oracle; 80,640 words over
three first guesses with negative and signed-zero values, columns
below the first guess and a non-monotonic column).

#### WOOF's own GEFS-Aerosols conversion (not the fork's)

The fork ships no recipe that makes these fields, so when an intermediate
does not carry them, woof makes them itself (`woof/hex/gefs_aerosols.py`,
table `woof/hex/data/gefs-aerosols.v1.json`). This is WOOF's conversion,
not the fork's and not NOAA's output: the records' map source is
`WOOF conversion of GEFS-Aerosols`, their description names the cycle, and
the init and boundary receipts carry an `aerosol_inputs.conversion` record
(the cycle, the leads and weights, the objects read, the levels and grid
written, the input and output digests). An intermediate that already
carries all ten fields is used as it is; one with only some is refused.

- Source: NOAA's public GEFS bucket (noaa-gefs-pds, NODD open data; NOAA
  asks that modified data is never presented as unaltered NOAA data, hence
  the labels), the GEFS-Aerosols run
  `gefs.YYYYMMDD/HH/chem/pgrb2ap5/gefs.chem.tHHz.a3d_0p50.fFFF.grib2`
  (00/06/12/18 Z, f000-f120 every 3 h, 0.5 degree, PMTF/PMTC in µg/m3 on
  the 64 FV3 layers, no pressure, temperature or ak/bk in the file). Only
  the ten records per layer that pull request 320 reads are moved (byte
  ranges from the `.idx`, about 117 MB per lead; the sea salt is left), with
  the control member gec00's surface pressure, temperature and specific
  humidity (pgrb2a/pgrb2b 0.5 degree, 1-1000 hPa). Files are cached under
  the hex cache root (`gefs-aerosols/<cycle>/fFFF/`) and reused while their
  digests hold.
- Cycle: the newest cycle at or before the series' first time whose last
  needed lead is published, one cycle for the whole series; an
  intermediate between two 3-hourly leads gets the two leads' mixing
  ratios blended linearly in time.
- Layer pressure: 0.5 (p_k + p_k+1), p_k = ak_k + bk_k ps, with GEFS v12's
  `global_hyblev.l65.txt` (the UFS fix file, sha256 recorded in the table)
  and gec00's surface pressure, as UPP computes the pressure the published
  concentrations were made with. Checked against gec00's published PRES on
  layers 1-4 (2026-12-22 00Z f003): median difference 9-10 Pa, 99th
  percentile under 110 Pa (each field's own 0.5-degree remap).
- Density: UPP's moist RHOMID, p / (Rd T (1 + 0.608 max(q, 1e-15))),
  Rd = 287.04 (UPP INITPOST_NETCDF.f and MDLFLD.f, where the model's
  µg/kg became the published µg/m3 as DUST * RHOMID), so the published
  number is inverted with UPP's own rule. T and q are interpolated linearly
  in ln p from gec00's isobaric levels to each layer pressure and held
  constant beyond 1 and 1000 hPa (the aerosol run publishes neither; the
  control member's are the nearest published state).
- Mixing ratio c 1e-9 / rho on each layer, then linear in ln p onto the
  intermediate's own TT pressure levels, the lowest layer's value below it
  and the top layer's above. A native-level intermediate (3-D PRES) is
  refused.
- Grid: the source's own 0.5-degree latitude-longitude grid, cropped to the
  mesh with four cells to spare, appended to a copy of the intermediate in
  its own byte order; the producer interpolates each record from its own
  grid, as it does for every other field.

Gates: every float32 word of the conversion equals an independent
column-by-column NumPy computation (plain loops, `np.interp`): 81,000 of
81,000 words on the real 2026-12-22 00Z f003 lead over the southern US
plains (ten species, ten levels) and 10,080 of 10,080 on synthetic columns
with deep lows, high terrain and negative packed humidity
(components/hex/tests/test_gefs_aerosols.py; the real-lead test runs with
WOOF_NETWORK_TESTS=1). The decode through the CPU bridge's GRIB2 reader
equals ecCodes 2.48.2 word for word on that lead (518,400 of 518,400
concentration words, 810 of 810 surface pressures).

With the opt-in, the case-7 carrier also declares smoke_fine, dust_fine and
dust_coarse, as the boundary carrier does: the producer declarations were
recorded with the fork's smoke and dust off, and the worker writes a
scalar only where its carrier declares it, so the init kept no smoke or
dust before. End to end on aero (2026-12-24, `woof hex regional --source gfs
--cycle 2026-12-22T00 --hours 3`, 12 km over 33N 108W, 3,815 cells, hrrrv5,
`--aerosol-inputs gefs-aerosols`), the init and all four hourly boundary
files carry smoke (0.10-2.5 ug/kg) and fine and coarse dust; the 01 and 02 Z
boundaries blend the f000 and f003 leads at 1/3 and 2/3. Without the flag,
the same case on this branch and on main gave identical init and boundary
words (13,587,162 and 4 x 5,415,237) and receipts that differ only in
timings, memory and file_id.

The rest of 85a3243e's smoke changes need nothing new on the hex route:
mpas_atmphys_driver_smoke.F and the physics registry.chemistry.xml are
byte-identical to 44c0849's. SMOKE 5d2c71e2..05cd754 only replaces
`isnan(kvh)` with `ieee_is_nan(kvh)` in dust_fengsha_mod.F90, which gives the same
words under the fork's flags, so no smoke_05cd754 graph is added. Pull
requests 215 (anthropogenic emissions) and 169 (RRFS-A smoke and dust
starts) are in both producer pins already.

### The dust file of the RRFS smoke and dust scheme (`woof hex dust-file`)

The RRFS suites carry NOAA's FENGSHA dust on the GPU, but it reads its soil from a file made for the mesh
(`dust_input`: sand and clay fraction, threshold friction velocity, sediment supply, monthly drag partition), and
nothing made that file. `woof hex dust-file --mesh FILE --output dust.init.nc` makes it for any mesh, global or regional,
from NOAA's published 0.1 degree data (FENGSHA 2022 v3.2, 59 MB, no account; `--show` prints the size, address and
terms and fetches nothing; `--input` takes another file). Dust stays off by default.

- `woof/hex/cell_overlap.py` gives the exact area each latitude/longitude box shares with each cell, in the plane of
  longitude and sin(latitude), with neighbouring cells cut at the same points, so nothing is lost or counted twice. It
  serves any field on such a grid: amounts are conserved, and means can have weights.
- The sediment supply times area is kept, checked to one part in a million: against the source's total on a global mesh,
  cell by cell (each covered exactly once) on a region. Source points without soil or threshold are left out (1.5%). The other four fields
  are means weighted by the supply. NOAA's tool (rrfs-workflow `chem_prep_dust.sh`) interpolates between the four nearest
  points of a 3 km file that is not public, so its file differs from this one.
- Averages raise less dust than the source boxes one by one (numbers in `smoke.md`). `--conserve dust` fits supply,
  threshold and drag to that dust instead, for strong wind and for one friction velocity (`--reference-ustar`, 0.7 m/s if
  not given), which the file carries as `reference_friction_velocity_m_s`. Averages stay the default.
- See `components/hex/docs/smoke.md` for the forecast options.

### RRFS smoke runs: num_chem and the hourly fire files

With `config_smoke_scheme = 'on'`, `config_dust_scheme = 'on'` or
`config_anthro_scheme` not `'off'`, the RRFS route (44c0849 and 1d6e370e)
needs `&chemistry num_chem` to equal the number of chemistry scalars the
run's packages allocate: 1 for smoke_fine, 2 for dust_fine and
dust_coarse, 1 for unspc_fine (simple_aero and the gas-aerosol options).
The fork sizes its chemistry arrays by `num_chem`. With the Registry
default of 0 and smoke on, native 44c0849 writes `chem(:,:,:,1)` past an
upper bound of 0 (module_add_emiss_burn.F90:78) and aborts on a corrupted
heap at step 3. A larger value reads and writes past the chemistry rows of
`scalars`. Neither has a defined result, so the route now refuses any
other value by name and gives the count to set. The default decks have
smoke and dust off, so they are unaffected.

Recurring deck input streams other than `surface` and `lbc_in` are now
read on their own alarms before the step, as the MPAS core's time loop
reads them. Before this change they were read once at the start, and only
when `--stream-input` named the file. The one an RRFS smoke deck uses is
`smoke_retro_input` (`smoke.init.retro.$Y-$M-$D_$h.$m.$s.nc`, hourly: e_bb_in,
frp_in, fre_in). The rules follow the framework:

- the alarm first rings at the start, then at the first step at or after
  each whole interval;
- the file is the template at the latest `filename_interval` at or before
  the step;
- the record is the latest `xtime` at or before the step (the first record
  when the file has no `xtime`, the previous file when every record is
  later).

The files are looked for beside the deck, then beside the init; a
`--stream-input` file is the start-time file and its directory is searched
first. Before the first step the run finds every file it will read, or it
is refused with the file's name, where native would stop at that hour. The
receipt's `timed_inputs` block lists each read.

Without this change, a run kept the first hour's fire power for the whole
forecast. A deck that named the files only by their template read none of
them and ran with no fires.

The reads are checked against a native 44c0849 2 h run of the 1,057-cell
12 km case (GFS 2026-12-21 18Z, RAVE fire power, smoke and dust on,
num_chem = 3). They come at the same steps (1 and 51), and they take the
same files. Every word of native's frp_out at 18:30 and 19:30
(1,057 of 1,057) is the fork's
`1e-6 * frp_in * coef_bb_dc` of the file hex reads. The previous hour's
file matches none of the 70 cells whose power changed.

The reads cover a run on one process, including on Metal. Ranks, LTS
classes, resumed segments and moving regions with such a stream are
refused by name.

### Ertel PV and the PV tendency budget on the RRFS 1d6e370e route

The RRFS fork 1d6e370e lists the PV block in its default output stream
(Registry.xml:967-985), and RRFS's convection_permitting and
mesoscale_reference decks (rrfs-workflow 08eee4ce
`fix/stream_list/*/stream_list.atmosphere.output`) write it: `ertel_pv`,
`u_pv`, `v_pv`, `theta_pv`, `vort_pv`, `iLev_DT` and the budget
`depv_dt_{lw,sw,bl,cu,mix,mp,diab,fric,diab_pv,fric_pv}`, `dtheta_dt_mp`.
The route now computes them as the fork does, and the row's
`default_streams_omit` (the interim omission) is gone. The 44c0849 row keeps
its six-field omission, because the hrrrv5 deck writes none; a deck that lists
them is written.

- The fork's `mpas_pv_diagnostics.F` is byte-identical to MPAS-A v8.4.2's, so
  the module is `woof.hex.mpasdiag.pv_v842`. `woof.hex.mpasphys.rrfs.pv_output_rrfs`
  binds it to the run's pools in native's layout. It is called from
  `ForkOutputDiagnostics` after the convective module, only for the fields a due
  stream writes.
- The budget reads the dycore's `u_euler`, `w_euler` and `theta_euler` tendencies.
  The RRFS dycore hands over the last substep's rk_step 1 words, and only on a
  step whose output writes a budget field. `dtheta_dt_mix` is formed from
  `theta_euler` inside the budget, as native forms it.
- `rho_edge` is native's end-of-step `h_edge`, and `uReconstructX/Y/Z` are
  native's end-of-step reconstruction of `u`. `tend_u_phys` is the resident
  coupling's word, which already holds the PBL (and Tiedtke cumulus)
  edge tendency. The budget's in-place `tend_u_phys += u_euler/rho_edge` is
  written back as native leaves it.
- The run's own `theta` and `rho` output words are not touched.
- Same-host ranks and limited-area cuts are refused by name. On those runs the
  hex-written default stream leaves the block out (the row's
  `default_streams_omit_unsupported`, a named departure), so a suite-named run
  with no deck still completes. A deck that lists the block is refused.

The vertical curl in the friction term adds each vertex's edge terms in
native's single-block edge order (`PVDiagnostics.set_global_edge_order`, the
first appearance over `edgesOnCell`). In file order, `depv_dt_fric` differed in
about 98,000 of 141,000 words.

Gates. The case is x1.2562, GFS 2026-12-20 00Z, run with
`--physics-suite rrfs_convection_permitting --physics-mode exact --numerics
strict` and the fork deck with the PV block, for 1 h at dt 300 s, writing every
30 min. The oracle is native fork 1d6e370e, built by
`components/hex/tools/hx11_referee/build_rrfs_model.sh` (GNU 15.2 strict, one
rank).

- **Graded on native inputs.** A passive tap writes the native PV module's pool
  words before and after each of its three output calls. Its history and diag
  files equal the untapped run's. Native's local edge order is mapped to file
  order.
  - On CUDA (RTX 3070, sm_86), the module as `pv_output_rrfs` binds it gives
    0 of 9,785,457 differing words against native over the 17 fields. The
    count also covers its `tend_u_phys`/`w_euler`/`theta`/`rho`/`dtheta_dt_mix`
    side effects and the adapter's `rho_edge` and `uReconstructX/Y/Z` formed
    from native's `rho_zz` and `u`.
  - On Metal the count is the same: 0 of 9,785,457.
- **Whole forecast.** CUDA's and Metal's f000 history and diag files equal
  native's word for word (7,528,952 and 548,255 words). Later frames do not:
  the route's prognostic state departs from native's on this case, with PV
  output on or off. That divergence is not new; `cuda_driver_rrfs` makes no
  whole-forecast claim.
- **Existing fields.** Without the PV fields in the deck, the branch equals main
  in every word of all six files. Adding them changes no other field's word.
  The suite-named run with no deck now completes and writes the block.
- **Metal against CUDA.** The PV calls captured in the Metal forecast, replayed
  on CUDA, give 0 of 5,660,072 differing words per call.

### RUC hydraulic SPP on the RRFS route (`&spp config_spp_lsm`, correct mode)

RUC 8c9f1a8, as the RRFS fork runs it, copies `pattern_spp_lsm` into
`rstoch` and never reads it. With `&spp config_spp_lsm = .true.`
(`--physics config_spp_lsm=true`) on the RRFS fork route (hrrrv5, RUC on
hex-cuda), correct mode applies the operator the WRF route applies
(`woof.core.ruc_spp`, WRF V3.9.1 `module_sf_ruclsm.F:6358-6365`) at the end
of SOILPROP, before SOILMOIST, at every soil level: `field_sf = hydro *
p`, then `hydro = hydro * (1 + p)`, in FP32 round-to-nearest. The pattern is
the MPAS suite route's SPP law (`woof.hex.spp`, WRF's `spp_lsm` parameter
row, the run's `--stochastic` member and seed), one value per column at
every level, and zero in a regional mesh's boundary zone. The receipt lists
`spp: {schemes: [lsm]}`. Exact mode refuses `config_spp_lsm` by name, and
`config_spp_pbl` / `config_spp_conv` stay refused on this route. Without the
switch the RUC kernel is the pinned source (its digest is unchanged), so
default output changes only when `config_spp_lsm` is on. It runs on the
resident RUC slot only; the native library route refuses it. The default
build keeps subnormals, as the WRF route's kernel does; the opt-in
`GPUWM_FWD_SPEED=1` build flushes them and its multiplies are not
round-to-nearest, so its words differ from the WRF route's.

### 256-level hex member init and TC potential intensity

The hex GPU
member init (`woof/hex/init_gpu/physics.cu`) and the TC diagnostics'
potential-intensity sounding (`tc_climate/potential_intensity.cu`) held
per-thread columns of 128 levels and refused deeper meshes. Both bounds
are now macros whose default is 128 (`MAX_FG`/`MAX_Z`, `PI_MAX_LEV`): a
mesh of 128 levels or fewer compiles the unchanged text (the PI source
preprocesses to the old literal source, and the deep builds reproduce the
shipped words at 64 levels), and a deeper mesh prepends a 256 define.
Past 256 is refused by name. A 200-level resampling of the PI reference
sounding gives the reference PI to within 0.4 m/s.

### Pieced tape for the compiled hex reverse

A taped rule's reverse launch whose Wengert tape (threads x node budget) does not fit one allocation runs in pieces
of whole thread blocks. On Metal it pieces past the MLX 2**31-element per-array limit or 80 % of the free working
set; on CUDA it pieces when the tape allocation fails. `WOOF_AD_HEX_TAPE_PIECE_GB` caps a piece. A tape that fits
stays one piece on the kernel text as generated, so default results do not change. With the deterministic scatter
the pieced gradients are word for word the unpieced ones: the scatter streams the unpieced launch's chunks across
the pieces. That held on the x1.40962 start, whole step with every rule taped, binary32 and binary64, on CUDA (A6000)
and Metal. On Metal the two gather tests that grew a 19.8 GB tape now pass. Design, measurements and limits:
`components/hex/docs/differentiable/COMPILED-REVERSE.md` ("The pieced tape").

### Late nests from a streamed parent

A nest that starts mid-run from its
parent (`start_from = "parent"`) runs with `[tiles]` on for its parent, on
the first leg and on restart legs. The birth copies the streamed parent's
host store onto its resident state before it interpolates; a resume's
second birth reads only setup arrays, which the restore point leaves alone.
The nest itself is still built resident: if the plan streams it, the run
is refused by name (give it `tiles = { mode = "off" }` or `start_from =
"analysis"`). Covered by CPU wiring tests; not yet run on a card.

### Spawned nests that stream on one card (`[tiles]`)

A nest born by a `spawn` trigger whose plan streams it was refused at birth. It is now built one tile window at a
time from the live parent into host stores, with the same words as a resident birth and as resident steps after
it. A restart from a checkpoint in which such a nest already exists is refused by name: resume before its birth, or
run that nest resident. So are such a nest that moves (or sits under a moving nest) and an adaptive-step birth that needs a wider tile halo
than planned. Land and physics state are prepared per window by the same code the split (multi-card)
birth uses. Checked on CUDA and Metal on a synthetic two-domain case (Kessler, Noah, YSU, RRTM/Dudhia); a
fast-mode warm-bubble storm born streamed held the resident birth's words after 30 minutes (CUDA); not yet run on a
real-data case.

### Conditional nests (`[hex_nests]`): runs the look does not reach are refused

`--nest-triggers` is now refused by name, before any card or member
preparation, wherever the look was silently dropped: the partitioned
same-host executor on the ArWen-physics route
(`--samehost-devices`, `--hosts`, or a partition the door picks), and a
moving (storm-following) run (`hexNestsMoving`: the case `physics_args`,
`--forecast-arg` or a segment). Conditional nests run on whole globes,
zoom globes and limited-area regions. No numerics change.

Under active full-step LTS on one card (both physics routes) the look now
runs at macro boundaries: each rate class scatters its owned area cells of
every look source into one global device buffer (through a device copy of
its `cell_l2g`) and the unchanged evaluator runs on those buffers, on CUDA
and on Metal. A cadence that is not a whole number of macro steps is refused
by name; several cards and moving runs stay refused. Unarmed runs are
unchanged.

On the MPAS suite route a run on one card with trigger looks may write
checkpoints (`--checkpoint-hours`). A resume (`--restart-from`) with trigger
looks is refused by name: the checkpoint does not hold the look's firings,
sustain counters and cooldown.

The `mucape` and `uh25` sources can also be formed without a card:
`woof.hex.most_unstable_cape` is the convective kernel's CAPE and CIN over
numpy columns, `nest_look_dycore.updraft_helicity` its 2-5 km helicity, and
`DycoreLookSources(numpy, ...)` forms both. About 95 % of columns get the
kernel's words and the rest agree to rounding, except a parcel whose
saturation step does not settle: it keeps the CAPE summed so far, and one ulp
of input decides that, in the kernel too. Runs on a card are unchanged.

A moving run killed after a move that stayed in memory resumes from the seal its forecast wrote since. Before, `--resume`
looked only at states up to that move, so it went back past the move, or refused when there was none.

On time-step classes a moving run's recovery seals now keep each class's own state, so a killed run resumes word for word
(it was 0.024 K rms off in theta after 30 min). A checkpoint's class files hold only the words that differ from the
global carrier and leave out the mesh. On a 16,800-cell run with
three classes that is 238 MB beside a 525 MB carrier, where the full form took 1.7 GB. Class files written before are still read; older versions refuse the new ones. A run on
time-step classes still resumes from a seal or checkpoint without class files, and says in one line that it does not
continue word for word.

`woof hex moving run --repeatable-moves` (off by default) makes the region's moves depend on the forecast alone: a wanted
move lands `--move-lead-checks` checks later and the forecast waits there for its member. By default a move that can wait
is put off while its member is being prepared, so a busy machine can change when the region moves. There is
no `--member-fallback` in this mode, because it picks among the members that happen to be prepared. A numerical failure
is retried from the last seal `--max-retries` times; then the run ends with
`segment N failed M times; stopping (--repeatable-moves has no member fallback)`. A member that fails or takes longer than `--hold-for-member-seconds` ends it with a line naming the member, the move's
time and the reason. `--resume` continues either from the last seal.

### Moving the hex fine region on conditions

`[hex_refine]` (`woof/hex/refine_policy.py`) decides when a moving run's one fine region should move onto a storm
because a condition holds, in the `[hex_nests]` grammar (area, `when` blocks of field tests with `cover_km2` or
`object_km2`, earliest/latest, cadence, sustain, cooldown, `max_firings`, `merge_km`), plus `min_dwell_s`,
`priority` (`biggest` or `nearest`) and `release` (`stay` by default, or `return` to the authored centre). Refused
by name in `--physics-mode exact`. R1 of the plan: the table and the decision only (CPU tests); the look in moving
segments and the move itself follow (R2, R3).

### In-run adaptive mesh refinement on the hex mesh (in progress)

**Damping between two time steps (default change, 23 Dec 2026).** Active full-step local time stepping, which moving regions
on one card and `[hex_amr]` runs use, now leaves the acoustic divergence damping off the edges where cells of two time steps meet
(`WOOF_HEX_LTS_INTERFACE_DAMPING=off`). With it on, those edges grew grid-scale noise near the model top: 12 to 16 K rms in
theta after 24 h with full physics on a 240 to 60 km mesh, against 0.2 to 0.7 K now and 0.2 to 0.5 K with one step for all
cells. No jump at four moves of a moving region or at an `[hex_amr]` refinement. Runs with one step are unchanged, in exact mode
too. `=on` brings the earlier scheme back, with a warning. A resume continues with its checkpoint's setting; asking for the
other is refused. Receipts record it (`interface_damping`).

Earlier results from the old scheme: the word-identity, restart and decision results of #1584, #1590 and #1596 stand, but
the upper levels of the 4 h run in #1590 were not checked. The moving-region and storm-following runs were judged on strongest wind and mass:
conservation, restart and stability stand, and they say nothing about this noise. `woof hex moving check --lts` runs without
damping, so it could not show it. Full tables: `components/hex/docs/fullstep-local-timestep.md`.

`[hex_amr]` (`woof/hex/refine_amr.py`) will add, grow and drop refined patches of the hex Voronoi mesh inside one
run (patch re-optimisation; every generator outside a patch is kept bit for bit). C0, merged: the table and its
refusals by name (acoustic LTS, multi-host MPI); the arm-time
capacity and card check (+15 % while two epochs are resident); the audit of global mesh lengths, which every epoch
must hold at the run's `dx_min` (`nominalMinDc`, so `config_len_disp`; `meshDensity` normalised to `dx_min`); and
LTS re-admission of a new epoch on an arm-time ladder with the far field's rates pinned
(`admit_mesh_rates(reference_spacing_m=, pinned=)`). C1: `rw-mpas` derives a patched epoch from only the rows the
patch touches (`MpasMesh::derive_patch`), equal word for word to a full derivation in the same numbering;
`rw_mpas_patch` writes that epoch with its old-id maps; `woof/hex/refine_epoch.py` builds the new epoch's tables on
the device from the old ones (gather and renumber carried rows, upload touched rows); and the G2 TRiSK identity checks
plus a test-only shallow-water TRiSK stepper. C0b: coarsening below the base mesh in the grammar
(`dx_max_km`, `[hex_amr.quiet]` with its own hysteresis; quiet tests are "stays below"), refused by name when the
quiet area cannot hold two ramps or when the cumulus scheme is off past 10 km; the LTS ladder spans `dx_min` to
`dx_max`, and an epoch coarser than `dx_max` is refused. C2: `rw_mpas_patch --generate` builds a patched epoch from a density change (midpoint seeding to refine, independent-set deletion to coarsen below the base, Lloyd and a sliver polish on the band only, the quality gates refused by name), and releasing a patch returns the base epoch word for word. Each adapt has a `woof.hex.amr_schedule/1` row (`woof/hex/refine_schedule.py`) carrying the lineage, footprint, density and epoch hashes needed for gradients through when and where the mesh adapts. AMR ramps default to 32 cells per doubling and are refused below 24 (the mesh door's bounds are unchanged); `near_miss_margin` and a pure `indicator_value` are added. C3: `rw_mpas_static --patch-from OLD.static.nc --patch-maps DIR` builds the static of a patched epoch: geography is read, on the original source pixels, only for the cells whose polygon changed, and every other row is the old static's, so the file holds the words of a full build (the design note's stored atlas at `dx_min` is not needed). The sampling factors must be the ones the old static was built with; an old static from another stream, nominal length, grid or land-use archive is refused. A patched epoch's grid now keeps the base grid's binary64 coordinate declaration, which it lost before. C4: `woof hex amr stage|prepare|run --case CASE.json` integrates a scripted list of refinements and removals. Each mesh is prepared before the run; at an adapt the forecast stops on a history frame, seals its state, and the next segment resumes on the next mesh. `woof/hex/refine_transfer.py` carries every cell and face the patch did not touch word for word and remaps only the rest; the mass left over from a terrain change is closed in the changed columns only. `woof hex moving check --family amr` measures the budgets and the pressure jolt of an epoch change on cell-mean terrain, which is what `rw_mpas_static` writes. A remapped resume no longer cuts the old mesh's running output accumulators with the new mesh's cell ids; that stopped any move onto a mesh with more cells. C5, first part: one forecast process runs every mesh of the case on one card. It prepares the next mesh beside the running one and hands the state over in memory; `--no-resident` starts a process per mesh, with the same words. Every mesh's time-step classes are measured from the finest cell of the whole run, so the far field keeps its step when a patch arrives. Each adapt row holds the state's hashes before and after the change, and history files name their mesh in the `mesh_epoch` attribute. `--seal-every-hours H` writes the state to disk on the way, and `--resume` continues an interrupted run from the newest state there, giving the uninterrupted run's words. `--physics-mode exact` is allowed: each epoch runs MPAS's exact physics (the dynamics keep a time step per cell class, which MPAS does not have), the remap between epochs has no MPAS counterpart, and the epoch after it, like a `--resume` in this mode, rings every physics alarm again, as an MPAS restart does; so an exact run resumed inside an epoch does not give the uninterrupted run's words. C6, first part: a case with `amr.when` and `amr.patch` instead of `schedule` decides its own adapts from composite reflectivity. It refines where the test has held for `sustain_looks`, moves a patch with its storm, joins patches that touch, splits one whose storms have parted, and releases one whose storms have gone, within `max_patches` and `max_cells`. A change decided at a look is made `adapt_lead_s` later; the forecast waits there if the new mesh is not ready, so adapt times never depend on the machine's speed. `amr-schedule.jsonl` records every look: each indicator, its threshold and margin, near misses, and for each adapt the last look before its indicator crossed and the first one after. Not yet: other look fields, coarsening below the base by the policy, and `--resume` of such a run. The 4 h test run of this part (#1590) placed its patch at the centre of an echo object joined from the wrong neighbours (fixed in #1640), so its patch position is not to be relied on; it will be rerun once the class-boundary noise below is fixed. `--adaptive-timestep on` is allowed: it replaces the time-step classes, as on a fixed mesh, so every cell takes the one step the Courant numbers allow; the step starts over from `dt_seconds` on each new mesh, which runs in a process of its own. Such a run takes no `--seal-every-hours` or `--resume` yet. `woof/hex/cell_map.py` takes any other per-cell field (a parameter map, a mask, weights) from one mesh to another through the same overlap operator: shared cells keep their words, the others get the area mean or, for categories, the largest donor; maps of successive adapts multiply, and the transpose is the adjoint. A run with no `[hex_amr]` table is unchanged.

If the controller of `woof hex amr run` ends, its forecast ends too: on Ctrl-C, `kill` or a closed terminal (`nohup` keeps the run
going) the controller stops it. After a `kill -9` or an out-of-memory kill, a forecast that waits for the controller's answer stops
by itself, and says so in its `forecast.log`, instead of holding the card for up to 6 h; a run on a fixed schedule ends with the
meshes its forecast had been given.

Nests run beside an adapting parent. `woof hex amr run --nest-triggers FILE` arms a `[hex_nests]` table: the run's controller looks
at each frame on the mesh that wrote it and keeps one count of firings, held looks and cooldowns for the whole run.
`woof hex add-nest OUT --watch` starts the nests, and `add-nest OUT --lat --lon` adds one by hand. The nest's boundary
frames come from every segment, each read with its own grid, on one lat-lon grid at the run's `dx_min_km`. With `[hex_amr]` a
table can test reflectivity only (`refl`, `storm_object`), its `cadence_s` is a whole number of history frames, and
the table cannot ride in `--forecast-arg` or the case's `physics_args` (refused by name). The looks and the boundary frames were
checked on a finished run with three meshes; no nest forecast has been run this way from start to finish yet.

`woof hex amr frames RUN --out DIR` writes a run's history frames on one mesh (its first, or that of `--onto FRAME`), so
ensemble members that refined in different places can be averaged or compared cell by cell. Shared cells keep their words;
elsewhere the atmosphere takes the area mean, winds are mapped as vectors, and soil, snow and categories come from the cell covered
most. Vorticity is left out on another mesh, and runs with rain buckets are refused. The frames are for comparison, not for
restarting a forecast.


### SPPT/SKEB on the simplified (T1) physics step (opt-in)

`SimplifiedPhysicsRegionalModel(..., stochastic=<StochasticConfig json>)`
(`--inner-physics simplified`) builds a `StochasticPhysics` on
`dycore.stochastic` and applies SPPT/SKEB to each step's simplified-physics
increment (`woof.hex.stochastic.perturb_update`: the increment is the held
tendency, perturbed by the same kernels as the full-physics x4 driver, then
added back). Off by default: no `dycore.stochastic`, the step is unchanged.
Forward only; the reverse refuses.

### Restoring a step-zero snapshot into a used column-physics seam

The MPAS column-physics seam's `restore_state` accepts a payload exported
before the first step into a seam that has since run: a carrier born by
stepping (the RRTMG o33d grid) is dropped, as on a fresh seam. A stepped
payload that lacks one is still refused.

### Strict numerics in the simplified physics and SPPT/SKEB kernels

`WOOF_HEX_NUMERICS=strict` also builds the hex simplified-physics kernels
(radiation, surface and boundary layer, land, edge-to-cell winds) and
`stochastic.cu` without FMA contraction or flush-to-zero. They used to ignore
it and build with NVRTC's defaults. Fast, the default, is unchanged.
This is for CUDA and Metal: on AMD (HIP) the backend adds `-ftz=true` after the
caller's options, so subnormals are still flushed there.

### Hex MPAS CAM radiation tables (rw-mpas decoder) and gfortran capture

`tools/cam_tables` (the bundled `rw_cam_tables` library) now also exports
the `rw_mpas_cam_tables_*` C ABI (version 1) that `cam_rad_v842.RustTables`
reads. It returns the raw words MPAS-A v8.4.2 `mpas_atmphys_camrad_init.F`
reads from `CAM_ABS_DATA.DBL`, `CAM_AEROPT_DATA.DBL` and `OZONE_*.TBL`
(35 arrays, 2,620,166 words, MPAS bounds and kinds; `pin` stays in hPa).
The tables are checked against their SHA-256 pins and may carry their MPAS
or WRF `run/` names (the bytes are the same). `woof.hex.mpasphys.cam_tables_v842`
finds the library (`WOOF_CAM_TABLES_LIB`, else the build or the bundle),
fetches the tables, and `open_tables()` returns the owner whose
`.upload(device)` feeds `cam_rad_v842.initialize()`.
`components/hex/tests/cam_rad_oracle/capture.py` builds the gfortran
MPAS v8.4.2 CAM witness capture (`run_columns.F90` plus the `witness.py`
adapter, MPAS sources unmodified and SHA-pinned). It writes
`cam-state.bin`, `cam-before.bin`/`cam-after.bin`, `raw-tables.bin` and
`init-constants.bin`. Against it, the decoded words differ in 0 of
2,620,166 words, and the 19 module arrays differ in 0 of 2,572,899 words
(`tests/test_cam_rad_v842_tables.py`, which also gates `initialize()` on
CUDA against the native module state). CAM radiation is still opt-in and
refused by the resident gate: its initialization is not on the ported
framework, and no whole forecast has run on it. No default changed.
Licence: the CAM sources and tables are under the WRF public-domain
notice (MPAS `physics_wrf/LICENSE`, `woof/data/cam3/README.md`). They are
fetched, never redistributed. The decoder is Apache-2.0 with no new
dependencies.

### Hex MPAS CAM radiation on the GPU (R2 suite route)

`config_radt_lw_scheme = 'cam_lw'` and `config_radt_sw_scheme = 'cam_sw'` now
run on CUDA on the MPAS v8.4.2 suite route without the native MPAS library
(the ported framework and its resident GPU glue). Before, the route refused
them by name. The numerics are `cam_rad_v842`, the existing transcription
of MPAS-A v8.4.2 `module_ra_cam.F`, `module_ra_cam_support.F` and the CAM
branches of the radiation drivers. `woof.hex.mpasphys.cam_rad_resident_v842`
binds it to the route:

- camradinit runs once from physics_init, after the ozone climatology, as
  MPAS orders it. It reads the rw-mpas decoder's raw tables and writes
  the pools camradinit writes (`pin`, `ozmixm`, `m_hybi`, `m_ps` and both
  time levels of `aerosols`).
- Each radiation call builds MPAS's driver frame from the device pools.
- The absorptivity and emissivity carriers (`abstot`, `absnxt`, `emstot`)
  stay on the card for the whole run, as MPAS keeps them in driver arrays.

When a native MPAS library is given, the same table entry hands over to the
native-pool binding that was already there.

On Metal the unit goes through the facade's translator. Its six
oracle-local SAVE hooks are bound to their defaults there, because Metal
cannot hold one reference that may be device or thread memory; a forecast
never sets them. The Metal gate runs after merging (see the PR).

### RRFS NSSL two-moment on Metal

The hex RRFS NSSL two-moment module (`mp_nssl2m`, two and three moments) runs on Metal through the
translator, in strict and fast numerics. Strict Metal words equal CUDA's (pinned in
`components/hex/tests/test_rrfs_nssl_device_words.py`); fast numerics differ from CUDA's fast words by a
few binary32 rounding steps (largest difference relative to each field's range about 3e-6). The translator
learned what the module needs: a plain struct's space-generic member takes the space of what is stored in
it, a function-local array that a device pointer field is also given lives in a per-thread device slot,
methods of a space-generic struct called on an object in device memory get a device-qualified copy, and a
dependent member-template call resolves by its name and object.

The CAM unit compiles with NVRTC `--Ofast-compile=min`. NVRTC's default
optimisation of this one 14,000-line unit needed 13-15 GB of host memory
and more than 15 minutes; `min` takes about 0.6 GB and 3 minutes, and it
changes no word.

What is refused:

- A CAM run that restarts from a checkpoint. MPAS v8.4.2 never writes the
  carriers to its restart pools.
- A CAM run on a mesh with halo cells.

Evidence: with `WOOF_HEX_CAM_CAPTURE=DIR`, a forecast writes camradinit's
pool words and every camrad call's complete inputs and outputs.
`components/hex/tests/cam_rad_oracle/replay_native.py` builds gfortran
MPAS v8.4.2, using the pinned unmodified sources and the witness capture's
flags. It runs camradinit on the forecast's own mesh words, then runs
`camrad` on every captured input record in order, and compares every word.
On x1.2562 (2,562 cells, 55 levels) a 3 h strict, exact-mode forecast made
12 CAM calls, 6 shortwave and 6 longwave, with `config_camrad_abs_update =
'01:00:00'`. The comparison was BITWISE: 0 of 192,769,469 words differ.
That count covers the module words after camradinit (2,745,381),
camradinit's pool writes (3,673,967), every camrad argument after every
call (183,604,740) and the module words after the last call. On the
gfortran witness's 30 synthetic records, `cam_rad_oracle/replay_cuda.py`
also has 0 differing defined words on CUDA. A default (fast) 1 h forecast
runs to the end.

What is not covered:

- The pool-to-driver copies (`radiation_*_from_MPAS` and `_to_MPAS`) are
  the transcription's own. The replay starts at camrad's argument list.
- In a longwave call, MPAS's `taucldc`/`taucldi` hold an uninitialized
  native allocation's words. No pool receives them, so they are counted
  apart and never compared.

`cam_lw`/`cam_sw` take the GPU like every other ported scheme. The default
suites select RRTMG, so no default changed.

### Hex warm-pool cumulus bias and the New Tiedtke opt-in

The default hex `convection_permitting` suite's Grell-Freitas cumulus is a known regional bias over warm-pool
oceans: on Ian 2022 at 120 km the Gulf of Mexico off-track 10 m wind is 7.8 m/s against ERA5's 6.1 and latent heat
280 against 219 W/m2, and East Pacific liquid water is 170 against 82 g/m2. `--physics
config_convection_scheme=cu_ntiedtke` is an opt-in that removes most of it (Gulf 6.4 m/s, 244 W/m2; East Pacific
65 g/m2) but weakens the storm (999 against 995 hPa at 120 km; 989 against 985 at 60 km), under-makes trade-cumulus
cloud water and does not meet the coupled wake gate. No default changed. Numbers and caveats: PHYSICS.md, "Hex
`convection_permitting` on warm-pool oceans".

### Moisture advection for the column suites' cumulus schemes (default change)

With `--physics-suite arwen_mpas_column` the moisture-advection rate handed to the cumulus schemes was zero under
the default `config_monotonic`. `cu_physics` 3, 5, 6, 16 and 93 now read MPAS v8.4.2's `(qv_new - qv_old)/dt`, in
correct and exact mode. The suite can pick Grell-Freitas (3) by itself, so a run that names no scheme can change.
MPAS-suite runs, the default, already formed the rate.

Convective rain after 1 h (CUDA, 3,531 cells at 5 km, 149 levels, limited area, one case), in mm:

| `cu_physics` | interior mean | edge-ring mean | largest edge cell |
|---|---|---|---|
| 3 Grell-Freitas | 0.154 -> 0.176 | 0.325 -> 0.165 | 5.5 -> 2.2 |
| 5 Grell-3D | 0.236 -> 0.245 | 4.03 -> 0.27 | 230.5 -> 3.7 |
| 6 Tiedtke | 0.00001 -> 0.044 | 0.00004 -> 0.00003 | 0.02 -> 0.02 |
| 16 New Tiedtke | 0.0051 -> 0.0053 | 0.0185 -> 0.0081 | 1.65 -> 0.34 |
| 93 Grell-Devenyi | 0.278 -> 0.296 | 0.386 -> 0.290 | 3.5 -> 3.2 |

With `cu_physics = 0` every word of the history files is the same as before (33,787,023 compared). These runs were not compared with
observations.

### Hex MPAS route: cld_incidence and cld_fraction_thompson on the resident GPU glue (opt-in)

`--physics config_radt_cld_scheme=cld_incidence` and `--physics config_radt_cld_scheme=cld_fraction_thompson`
(MPAS's `cal_cldfra3`, WRF `icloud = 3`) now run on the resident GPU glue of the MPAS v8.4.2 suite route. Before,
the ported framework refused them ("its scheme driver entry is not bound to the resident GPU glue"), and a run
with the native library left the resident path. Both use the same hex-cuda cloudiness slot
(`radshared_v842.cloudiness_slot`) that `cld_fraction` uses. The suites keep `cld_fraction`, so no default changed.
Evidence: three resident 2 h x1.2562 forecasts on CUDA (RTX 3070, sm_86), one per scheme, captured every
cloudiness call. Native MPAS v8.4.2's `driver_cloudiness` gives the same words on those inputs: 0 of 10,207,008
words differ (cldfrac, the q*rad_p copies, dx and xland). `components/hex/tools/build_native_cloudiness_deck.sh`
links the native build's own objects. `tests/fixtures/native_cloudiness_v842` keeps 64 columns of two calls per
scheme, which `test_mpasphys_resident_cloudiness_v842.py` replays on the device.

### Eddy sponge on a limited-area mesh (opt-in)

`config_rayleigh_damp_eddy_reference = "boundary"` (with
`config_rayleigh_damp_eddy_levels > 0`, one card, WOOF column route) lets the
Rayleigh eddy sponge run on a limited-area mesh, which holds no zonal mean.
The default, `"zonal_mean"`, keeps the refusal there and every word of a
global run. Neither WRF nor MPAS has this term, so there is no oracle; it is
gated on its properties.

- **Setting it:** `--dynamics config_rayleigh_damp_eddy_levels=N --dynamics
  config_rayleigh_damp_eddy_reference=boundary`, on a run whose configuration
  carries the upper-damping block (a vertical spec with a sponge,
  `--cam-damping-levels`, `--damping-start-m` or `--rayleigh-u`).
- **Term:** `tend_ru -= rho_edge (u - u_driving) c(k)` on the top levels, the
  global sponge's ramp `c(k)`, on the solved edges.
- **Driving wind in time:** the boundary files' `lbc_u`, interpolated as the
  boundary state is (`end - (end - t) tendency`, float32) between the two
  files of the current interval, at the time the RK stage's relaxation zone
  uses.
- **Interior:** `lbc_u` must cover the interior. Files that hold only the
  boundary zone (zero, non-finite or fill values inside it) are refused by
  name; no reference is made up.
- **Restart:** nothing is carried; the reference is rebuilt from the files and
  the clock.
- **Graphs:** the run's dynamics subcycles stay eager (no CUDA subcycle
  graph replay), since the host forms the driving wind at each stage.

### Hex MPAS route: W_MEAN under config_nwp_diagnostics (WOOF definition, opt-in)

With `&diagnostics config_nwp_diagnostics = .true.` (off by default) the
MPAS suite route also writes `w_mean` (WRF's `W_MEAN`, m s-1) in the
`diagnostics` stream. MPAS-A v8.4.2 has no W_MEAN, and WRF picks its
layer by eta (full levels with `znw` in [0.5, 0.8]), which a height-coordinate
mesh does not have. So the layer here is a WOOF definition: the full levels
where `p8w(k) / p8w(surface)` is in [0.5, 0.8], with `p8w` being WRF phy_prep's
interface pressure on the mesh column. This is the closest match to WRF's
dry hydrostatic eta. The history variable's `long_name` and its `definition`
attribute say that it is WOOF's.

Apart from the layer it follows WRF 4.7.1 `module_diag_nwp.F`. Each step adds
that step's column mean of w over the layer. The written value is the
interval's sum divided by the number of steps folded in the interval (WRF's
`w_mean / idump`). Because the steps are counted, this also holds under an
adaptive step. The field is reset after the frame that carries it, and a
checkpoint continues a half-finished interval. It is computed only when a
stream due in the run carries `w_mean`. Without `config_nwp_diagnostics`
nothing is allocated, and default history is unchanged.

The other nwp_diagnostics fields keep their values. WRF's `UP_HELI_MAX` is
not repeated: the route's `updraft_helicity_max` is MPAS's own 2-5 km field.
Tests (`components/hex/tests/test_mpas_nwp_diagnostics.py`):
- the device fold matches a NumPy reference word for word (`w_mean_reference`);
- the interface pressure is WRF's `nwp_prepare` value word for word;
- the interval mean and reset match the WRF route's own `nwp_windows` kernel
  run on the same step sequence.

### Fitch wind farms on a limited-area mesh, MPAS suite route (opt-in)

`--wind-farms TABLE` (upstream's Fitch turbines in MPAS's MYNN) now runs on a
limited-area MPAS suite run (`config_apply_lbcs`); it was refused there. A
global run is unchanged, word for word.

- **Placement:** the turbines go to the interior cells only (`bdyMaskCell ==
  0`), each to its nearest cell centre in binary64, by the rule the WOOF
  route's regional `fitch_wrf` uses (`woof.hex.wind_farm.interior_columns`,
  `woof.windfarm.cells.place_on_cells`): the same turbine lands in the same
  cell on both routes.
- **Refused by name:** a turbine beyond the cut (more than two equal-area
  radii from its nearest centre) or in the specified/relaxation zone; there is
  no silent move to the nearest edge cell, so trim a TABLE to the region.
- **Inventory cropped:** `--wind-farms uswtdb` (the national inventory) is
  cropped to the region first, as the WRF route keeps a domain's interior
  turbines of an inventory: a turbine is kept exactly when the placement
  above would accept it (nearest cell interior, within two equal-area radii;
  a turbine equidistant from two centres goes to the lower-numbered cell,
  as in placement), and every other is dropped. The run's `WIND_FARMS`
  attribute and `wind-farms.json` carry `inventory_crop` with
  `input_turbine_count`, `turbine_count` (kept), `outside_domain_count`
  (dropped), `beyond_mesh_count` and `boundary_zone_count`; a region with no
  inventory turbine runs without farms and says so there. A global run is
  unchanged.
- **Still refused:** a partitioned or multi-rank run (no rank owns a turbine's
  column across a partition), a PBL other than MYNN, and `--wind-farms` on a
  regional WOOF-ArWen run.
- **`woof hex regional --wind-farms TABLE`** passes the table to the forecast
  door and refuses a multi-card region, a missing table, a non-MYNN suite or
  the ArWen route before the mesh is built or anything is downloaded.

### Digital filter initialisation on hex (opt-in: DFL, DDFI, TDFI)

MPAS-A has no digital filter initialisation (DFI); hex now runs WRF's
(`share/dfi.F`, byte-identical in WRF 4.6.1, 4.7.1 and 4.8.1), off by
default. It runs DFL (`dfi_opt = 1`, digital filter launch), DDFI (2) and
TDFI (3) on the MPAS suite route, the hex default, and on the column route
(`--physics-suite arwen_*`), on one card (CUDA, or Metal through the backend facade) at a fixed
step over the filter window from a fresh start (`woof/hex/dfi.py`):

- **Setting it:** `woof hex forecast --dfi-opt 1 [--dfi-nfilter N]
  [--dfi-cutoff-seconds S] [--dfi-fwdstop-seconds S] [--dfi-savehydmeteors 1]`;
  WRF's defaults (filter 7, Dolph; 3600 s cutoff; a 3600 s window). WRF's
  limits on the controls apply (`woof.dfi_control`), and the window midpoint
  must be a whole number of steps. The same controls come from a WRF
  namelist: `--dfi-namelist namelist.input` reads `&dfi_control` (dfi_opt,
  dfi_nfilter, dfi_cutoff_seconds, dfi_savehydmeteors and the
  `dfi_bckstop_*`/`dfi_fwdstop_*` dates) with WRF's own importer, reading the
  dates against `&time_control`'s `start_*` or, without them, the run's
  analysis (a namelist whose start differs from the analysis is refused).
  `woof go` with `[model] engine = "hex"` reads WRF's DFI keys from `[shared]`
  or the `[[domain]]` and passes them to the forecast door; a hex go run is a
  limited-area region, so it runs DFL, and `dfi_opt` 2 and 3 are refused there
  by name. WRF's other DFI keys are read only where hex does what they say:
  `time_step_dfi = -1`, `moist_adv_dfi_opt = 0` and `dfi_constant_bc = false`
  (anything else is refused by name); `dfi_write_filtered_input`,
  `dfi_write_dfi_history` and `dfi_time_dim` take any value, because every hex
  run keeps its filtered start (`dfi-filtered.pkl`, and the forecast's first
  frame) and its legs' frames.
- **What runs:** a filter leg integrates forward over the window, summing
  hex's prognostic state (rho_zz, rho_zz theta_m, rho_zz u, rho_zz w and every
  scalar, the scalars floored at zero as WRF floors moisture) after every
  step, step 0 included, with WRF's coefficients. It seals the route's own
  checkpoint at the window midpoint and writes the filtered state, with the
  saved diagnostics rebuilt from it on the card, to
  `dfi-filter/dfi-filtered.pkl`. The forecast then resumes from that
  checkpoint with the filtered state in place of the carried one; as in WRF,
  it starts at the window midpoint. `dfi-initialization.json` records the
  options, the pass, the coefficients' sha256 and the checkpoint the state was
  filtered for (the forecast refuses any other).
- **Shared with the WRF route, not copied:** the coefficients and the pass
  schedule come from the Rust DFI runtime (`tools/dfi-runtime`), which is
  word-checked against compiled WRF `dfi.F` for every `dfi_nfilter`; the sums
  and the normalisation run in the WRF route's `dfi.cu` row kernels.
- **The surface after the filter (WRF's `dfi_array_reset`):** the filtered
  start takes WRF's reset surface fields, from the forward pass's start (the
  analysis) and its end, by WRF's rule (the WRF route's `dfi_reset.cu`): snow,
  snow depth, snow cover and canopy water are the larger of the two; skin
  temperature, soil temperature and soil moisture (RUC also qvg, tsnav,
  soilt1, smfr3d and keepfr3d) are the analysis's wherever the reset snow
  cover is zero, and keep the pass's end value under snow. With
  `dfi_savehydmeteors = 1` every one is the analysis's. The reset goes into the
  physics pools before the physics initialisation reads them.
- **`dfi_savehydmeteors = 1`:** as WRF's `dfi_save_arrays` and
  `dfi_array_reset`, only water vapour among the scalars is filtered; every
  other scalar (hydrometeors, number concentrations, aerosols) is the
  analysis's, floored at zero, at the start of the forward filter pass and in
  the filtered state. For DDFI and TDFI the backward leg also records where the
  analysis was saturated (relative humidity 1, or cloud water or ice above
  1e-6), and the filtered vapour is raised to saturation there, with WRF's
  saturation formula at hex's temperature and pressure; theta_m is held, as
  WRF holds its moist theta.
- **The first frame's `surface_pressure`:** a filtered start writes MPAS's
  surface pressure diagnostic (the microphysics driver's formula) from the
  filtered state into the pools after the physics initialisation, so the
  forecast's first frame carries the surface pressure of the state it
  starts from.
- **Differences from WRF:** WRF filters its own variables (u, v, w, theta,
  geopotential, mu, moisture); hex filters its prognostics. After DFL the
  fields WRF does not reset (the rest of the land, physics, chemistry,
  stochastic and coupled-component state) continue from the unfiltered
  integration at the window midpoint, where WRF carries them from the end of
  its forward pass. WRF's hydrostatic rebalance after the reset is the
  dycore's own diagnostic rebuild (MPAS's equation of state).
- **DDFI and TDFI:** `woof hex forecast --dfi-opt 2|3
  [--dfi-bckstop-seconds -S] [--dfi-fwdstop-seconds S]`, global meshes. The
  backward stop defaults to -3600 s and the forward stop to the one that
  centres the forward filter window on the analysis (DDFI: -3600 s to 3600 s;
  TDFI: backward to -3600 s, forward -1800 s to 1800 s); the pass schedule is
  the WRF route's (`lifecycle`). Three legs:
  1. *backward* (`dfi-backward/`): the dycore alone from the analysis to the
     backward stop, with no physics and no output, as WRF's `dfi_bck_init`
     turns physics off. TDFI filters it with WRF's coefficients for the
     negative step and keeps the state at the window midpoint; DDFI keeps the
     state at the backward stop.
  2. *forward filter* (`dfi-filter/`): the ordinary forecast, with physics,
     from that state, its clock started where the state is valid (before the
     analysis), filtered over the forward window.
  3. *forecast*: a fresh start from the analysis with the filtered state in
     place of the analysis's dycore state and WRF's reset surface fields; the
     other land and physics fields and the clocks start from the analysis.
     Each hand-over is bound to the run's init file (sha256) and to the time
     it is valid at.
- **The backward integration:** MPAS's adiabatic, inviscid equations are
  reversible, so integrating backward by `dt` is integrating forward by `dt`
  the state with its velocities reversed (rho_zz u, rho_zz w and the saved
  normal and vertical velocities) on a sphere turning the other way (fEdge,
  fVertex, fCell, and u_init/v_init, negated), then reversing the velocities
  back. The backward leg does that with the dycore's own kernels and a
  positive step, so no kernel or step assertion changes. As WRF's
  `dfi_bck_init` sets `damp_opt = 0`, `diff_opt = 0`, `diff_6th_opt = 0` and
  `km_opt = 1`, the backward leg's dycore runs with MPAS's switches for those
  terms off: horizontal mixing (`config_horiz_mixing`, the Smagorinsky and
  fourth-order viscosities), the CAM upper viscosity (`config_mpas_cam_coef`),
  the upper w and u Rayleigh layers (`config_xnutr`,
  `config_rayleigh_damp_u`), the eddy sponge and LES diffusion; the leg's
  receipt lists what it switched. What WRF keeps, the leg keeps, each damping
  in the direction the pass marches: the third-order upwinding and the
  monotonic limiter in transport (the sign of the step on the upwind
  dissipation that the WRF route's negative step carries,
  `woof.core.advection.time_direction`), divergence damping (`config_smdiv`,
  WRF's smdiv) and the acoustic off-centering (WRF's epssm). A non-finite
  state stops the leg with the time it was reached. On the x1.2562 global case (`--dt 300`), a 1 h backward leg
  followed by a 1 h forward dycore-only return misses the analysis by
  RMS(miss)/RMS(1 h change) rho 0.45, rho_zz theta_m 0.87, rho_zz u 0.69,
  rho_zz w 0.98, scalars 0.31 with these switches, against 0.50, 0.88, 0.77,
  0.99 and 0.31 with the mixing and damping kept; what remains is the
  dissipation WRF also keeps, and the forward return's own mixing.
- **The column route (`--physics-suite arwen_*`):** the same selectors and
  controls run on WOOF's column-physics route over MPAS-A's v8.4.1 dycore,
  which takes the same reversal (it is the same dycore class), each leg its own
  `woof hex forecast` process on that route, because the route binds its mesh
  constants once per process (`dfi.run_column_dfi`, `dfi.run_leg_process`); the
  forecast after the legs is the door's own run. DFL's
  filter leg is the route's forecast over the window with its checkpoint at the
  midpoint, and the forecast resumes it (`--restart-from`) with the filtered
  dycore state. DDFI's and TDFI's backward leg builds the dycore alone on the
  reversed analysis, with the column run's own dycore settings and WRF's
  backward switches, and writes no frame; the forward filter leg starts from a
  copy of the init whose start time (`config_start_time`, `xtime`) is the
  backward result's valid time, because this route reads its clock from the
  init; the forecast starts fresh from the analysis. The legs write beside
  `--out`, in `<out>.dfi/` (this route's driver creates its own output
  directory). Differences from the suite route: WRF's surface reset is not
  applied (the column physics holds its land state inside the engine seam:
  DFL's land continues from the midpoint, DDFI's and TDFI's is the
  analysis's), and the first frame's surface pressure is the route's own
  diagnosis from the model state, which is the filtered state. Also refused
  there: `--analysis`, `--jedi-background`/`--background-hours`, `--nudging`,
  `--obs-nudging` and `--tc-climate`.
- **The adaptive step:** WRF's DFI holds a fixed step over its filter window.
  With `--adaptive-timestep`, DDFI and TDFI (both routes) run the backward and
  forward filter legs at the run's fixed `--dt`, and the forecast, which starts
  fresh from the analysis, takes the adaptive step. DFL with the adaptive step
  is refused by name: its forecast resumes the filter leg's fixed-step
  checkpoint at the midpoint, and no adaptive run resumes a fixed-step
  checkpoint.
- **Refused by name, with the reason:** the host backend; same-host ranks and
  `--hosts` (the sums, the filtered start and DFL's midpoint checkpoint are
  formed on one card's whole mesh, and the routes' checkpoints are one-card
  only); local time stepping (`--fullstep-local-timestep`, `--local-timestep`:
  the filter weighs one state per step on one clock, and between landings the
  rate classes are at different times); moving regions (a move remaps the run
  onto another mesh, and the filtered state is formed on and inserted into one
  fixed mesh); IAU; and a run that is itself a restart or a DA insert. For DDFI
  and TDFI also limited-area runs (no boundary values precede the analysis)
  and `--chemistry-config`.
- **More differences from WRF (DDFI and TDFI):** WRF moves water vapour in
  its backward pass with `moist_adv_dfi_opt`; hex transports every scalar with
  the dycore's own transport. The fields WRF does not reset after the forward
  pass are the analysis's in the forecast (WRF carries them from the end of
  its forward pass).

### Thompson cloud-collection table overrun (OB1)

MPAS and WRF Thompson read the cloud-water collection efficiency by rain and
snow as `t_Efrw(idx, int(mvd_c*1e6))` and `t_Efsw(...)`
(`module_mp_thompson.F:1994`, `:2183`). The second index has no upper clamp, so
once the droplet mean volume diameter reaches 101 um the read leaves the
100-wide table and `prr_rcw`, `pnc_rcw`, `prs_scw` and `pnc_scw` take the
memory after it. Fixed `nt_c` (1e8 to 3e8 per m3, `mp_thompson`) cannot get
there; prognostic `nc` (`mp_thompson_aerosols`) can, in thin low-number cloud.
In correct mode (the default) hex clamps the index at 100, the table edge, as
`idx` is already clamped (finding OB1, `--physics-correct-skip OB1` turns it
off). In exact mode the upstream read is kept and the kernel counts each
overrun; the step then stops with a message naming OB1, through the deferred
device check (no extra host sync). Both Thompson slots declare OB1, so exact
words are unchanged wherever the read stays in the table. Index words are held
in `components/hex/tests/mpas_ob1_v842/fixtures/ob1_efrw_words.json`.
The WRF route's Thompson (`woof/core`) is a separate port and is not changed
here.

### Kain-Fritsch lookup-table overrun (OB2)

`TPMIX2` and `TPMIX2DD` index the flat KF lookup buffer (TTAB, QSTAB, THE0K,
ALU; 110423 words) with `IPTB` and `ITHTB` unbounded
(`module_cu_kfeta.F:2404-2431`, `:2691-2713`). WRF prints a diagnostic when
`IPTB >= 220` or `<= 1`, or `ITHTB >= 250` or `<= 1`, and reads on: past
column 250 it reads the next TTAB column, past row 220 another table, and
far enough it leaves the buffer. In correct mode (the default, finding OB2,
`--physics-correct-skip OB2` turns it off) hex clamps `IPTB` to 1..219 and
`ITHTB` to 1..249, so every read stays in its own table. In exact mode the
upstream reads stay word for word, including those that land in the wrong
table; the kernel counts a read that leaves the buffer and the step then
stops with a message naming OB2, through the deferred device check. On the
oracle's 11776-column deck 1252 columns have an index outside the clamp range
and 415 of them change words in correct mode (63811 words); none leaves the
buffer, so exact mode does not refuse there. The WRF route's KF
(`woof/core/kernels/kf.cu`) is a separate port that clamps the flat table
offset; it is not changed. Words:
`components/hex/tests/mpas_ob2_v842/fixtures/ob2_kf_words.npz`.

### WRF-route findings on the MPAS suite route (FQ2-FQ11)

MPAS v8.4.2's own schemes carry ten of the quirks the WRF route corrects
(the FQ findings above), and the hex MPAS suite route corrects them in
correct mode (the default) under the same ids: `--physics-correct-skip FQ2`
(or `config_physics_correct_skip`) turns one off. Exact mode compiles each
scheme's text unchanged, so it stays word for word native MPAS v8.4.2. Each
hex-cuda slot declares its findings in the suite table; a native-cpu slot is
a named gap, as for the RP/OB/WB findings.

| Id | Scheme (slot) | MPAS v8.4.2 quirk | Correct mode |
|---|---|---|---|
| FQ2 | `bl_ysu` (pbl) | `bl_ysu.F90:1045` adds `hfx/cont` to theta, so the column gets `HFX*pi(1)` | YSU reads `HFX/pi(1)`; the published HFX is unchanged |
| FQ3 | `sf_mynn` (surface layer) | `psih2`/`psih10` from `z0/L`, `psih` and the log terms from `zt/L` | `zt/L` throughout (T2, TH2, Q2) |
| FQ4 | `sf_noah` (land surface) | `SSTEP` raises soil moisture below 0.02 to 0.02 from nowhere (`module_sf_noahlsm.F:4030`) | taken from the layer below, past the bottom from RUNOFF3; not in the WRF_HYDRO build |
| FQ5 | `mp_thompson`, `mp_thompson_aerosols` | below 0 C the graupel gain of rain-snow collection keeps its pre-limiter value (`module_mp_thompson.F:2623-2666`) | gain = what rain and snow lose, floored at zero |
| FQ6 | `rrtmg_lw` (radiation_lw) | the standard profile above the model top overwrites the model-top interface and top-layer temperatures | anchored at the model-top interface, both kept |
| FQ7 | `mp_thompson_aerosols` | the cloud-number balance forms `lamc` from the entry `rc` (`:2713`) | from the updated `xrc` |
| FQ8 | `sf_noah` (land ice) | `SFLX_GLACIAL` books only the snowmelt as RUNOFF1 (`glacial_only.F:410`) | liquid rain added to RUNOFF1 |
| FQ9 | `sf_noah` (snow) | the soil heat flux blends the arithmetic `DF1A`; the series `DF1H` (`:653`) is never read | blends `DF1H` |
| FQ10 | `sf_mynn` (surface layer) | Q2 capped at `1.05*qv1d` at every point, water included | capped over land only |
| FQ11 | `cu_kain_fritsch` (convection) | `PPTFLX = TRPPT - TDER` (L1546) can round a few ulp negative under the capped downdraft | floored at zero |

On x1.2562 (480 km, GFS 2026-12-20 00Z, CUDA, fast numerics) exact mode
stays word for word main's (strict and fast). One hour with one finding at a
time against none: FQ2 moves T2 by up to 2.1 K (rms 0.10), HFX by up to
19 W m-2 and PBL height by up to 250 m; FQ6 and FQ9 move T2 by up to 2 K
(rms 0.09 and 0.12); FQ3 moves only the 2 m diagnostics (T2 up to 1.2 K);
FQ5 and FQ7 move a few dozen to a hundred cells by small amounts (FQ7 cloud
number up to 6.8e4 per kg); FQ4, FQ8, FQ10 and FQ11 did not trigger in that
hour. After 3 h with all of them on, T2 differs by rms 0.08-0.11 K (up to
2 K) and OLR by rms 0.6-2.7 W m-2 across the mesoscale_reference,
convection_permitting and Thompson-aerosol/Kain-Fritsch configurations.
Metal applies the same findings; its correct-mode words sit as close to
CUDA's as its exact-mode words do.

FQ1 (Grell-Freitas) is not in MPAS's older GF (its deep rain already nets
the downdraft evaporation), and FQ12, FQ13, FQ17, FQ20 and FQ22 are WRF
dynamics or nesting findings with no MPAS-suite counterpart. FQ16 (Deng's
w factor) already follows `config_physics_mode` on hex. FQ18 (the AFWA
precipitation-type cloud top) is in the hex AFWA diagnostics, which are
not a physics slot: the driver hands them the run's physics mode and
skip list, so correct mode types the cloud top on the evident intent (the
WRF route's `afwa_ptype_cloud_top_intent`, the same kernel switch) and
exact mode keeps WRF's reading word for word. The receipt's
`afwa_diagnostics` block names `correct_mode: ["FQ18"]` when it is
applied; exact-mode receipts are unchanged.

### The same findings on the RRFS fork route

The RRFS fork (pins 1d6e370e and 44c0849) carries MPAS v8.4.2's own text for
YSU and the MYNN surface layer (`physics_mmm` is MMM-physics a4baf7f3, the
v8.4.2 tag) and for Noah, Thompson and RRTMG longwave (`physics_wrf`, byte
for byte), and its slots run the shared v8.4.2 ports. Correct mode (the
default) applies the findings those texts carry, under the same ids, as rows
of the fork's correction table (`woof.hex.mpasphys.rrfs.fork_corrections`,
skip with `--physics-correct-skip`); exact mode applies none and stays word
for word the fork's.

| Fork row | Slot / scheme | Findings |
|---|---|---|
| 1d6e370e | `bl_ysu` | FQ2 |
| 1d6e370e, 44c0849 | `sf_mynn` | FQ3, FQ10 |
| 1d6e370e | `sf_noah` | FQ4, FQ8, FQ9 |
| 1d6e370e | `mp_thompson` | FQ5, FQ26 |
| 1d6e370e, 44c0849 | `rrtmg_lw` | FQ6 |

RRTMG longwave runs in every RRFS suite, hrrrv5 included, so FQ6 changes the
default RRFS results. Not applied: FQ7 (no aerosol-aware Thompson on the
fork rows), FQ11 (no Kain-Fritsch), and the fork's own schemes, which are
different texts: MYNN-SFC v6.0.0 (`sf_mynnsfclay`) already starts `psih2` at
`zt/L` and has no Q2 cap; TEMPO and MYNN-EDMF carry their own rows.

On x1.2562 (GFS 2026-12-20 00Z, dt 300 s, 1 h, CUDA) exact mode is 0
differing words against main for rrfs_convection_permitting and
rrfs_mesoscale_reference. Correct mode against main after 1 h (max / rms):
convection_permitting T2 1.85 / 0.12 K, HFX 12 / 0.33 W m-2, PBLH 62 / 2.1 m,
OLR 11 / 0.44 W m-2, skin T 3.4 K; mesoscale_reference T2 2.7 / 0.14 K, HFX
13 / 0.60 W m-2, PBLH 218 / 8.3 m, OLR 22 / 2.1 W m-2. Metal applies the same
findings, and its correct-minus-exact change matches CUDA's.

### Hex reads outside an allocation: refusals and zeroed scratch (W09)

Where the pinned MPAS source reads outside an array, or a word nothing wrote, hex no longer carries the read
("native-defect parity"). Exact mode keeps the upstream read and refuses where it leaves the allocation; correct
mode (the default) refuses the truly undefined cases, zeroes scratch that a poison test shows is never consumed
(`WOOF_SCRATCH_POISON=ff` and `=00` give the same words), and defines a value elsewhere (findings OB1-OB6; OB6, the
optional Noah-MP v5.0 port's dynamic VIC depth, is under that entry).
This change has no default word changes. It refuses, with `ConfigurationRefusal` or `UndefinedReadRefusal`:
`aer_opt` outside 0-3 (`module_ra_rrtmg_sw.F:9331-9335`); a YSU column whose top is below 500 m (`get_pblh`
walks past `kte`, `bl_ysu.F90:1625,1655,1673`); GF shallow closure above 9 (`xff_shal` has 9 words,
`module_cu_gf.mpas.F:5008-5010`); a NaN potential evaporation in Noah (neither `ETP` branch runs, `ETA` stays
unset, `module_sf_noahlsm.F:2004`); a sf_mynn or MYNN-SFC v6.0 psi lookup at a negative table index
(`sf_mynn.F90:2135-2228`; MYNN-SFC v6.1.0 guards its six unstable lookups itself). It zeroes YSU
`tke_ysu(kte)` (`bl_ysu.F90:1279`), MYNN `ql` in `mym_condensation`, `bp(kte)` in `mym_predict` and the
`kts-1` downdraft reads of the DDMF sum (`bl_mynn_subroutines.F90:6233-6240`). Poison runs: the 24-column YSU
oracle deck and the RP7 MYNN column (DDMF and TKE budget on) give the same words with either byte and on main.
Tests: `components/hex/tests/test_w09_oob_refusals_v842.py`.

Correct mode defines three more such reads; exact mode refuses each. OB3: with a 3-D `aod5503d` and
`aer_angexp_opt` 1 or 2 the RRTMG-SW aerosol optics leave `aod550spc3d` unset
(`module_ra_rrtmg_sw_aerosols.F:278-286`); correct mode spreads each layer's 550 nm depth over the bands
with the 2-D path's rate (`ConfigurationRefusal` without it). OB4: a one-level ozone climatology read at
exactly that level's pressure leaves the table (`module_ra_rrtmg_vinterp.F:148-170`); correct mode takes
the level's ozone, exact mode raises `UndefinedReadRefusal`, and an empty table is refused in both. OB5:
MYNN's downdraft passes an unset `qcn` to its first condensation call (`bl_mynn_subroutines.F90:7585-7589`,
only with `config_mynn_edmf = 1` and `config_mynn_edmf_dd = 1`); correct mode starts it at 0. No MPAS input reaches OB3 or OB4 (the driver
passes `aer_angexp_opt` 3 and the 59-level ozone table), so they are keywords on `aerosol_optics` and
`rrtmg_swrad` and not in the suite ledger; OB5 is ledger row `OB5` and its images are left out of the
ahead-of-time pack (no preset sets `edmf_dd`). The RRFS MYNN-SFC `qstar` read is not corrected: the only
reader, `m_land_yang_2008`, computes `qstar2` and never uses it (`zq = zt`), so no output word depends on it.
Fixtures: `components/hex/tests/w09_fixtures/` (uint32 words), gated by
`components/hex/tests/test_w09_correct_definitions_v842.py`.

GFS surface group coupling switches. `GfsSurfaceSettings` (`woof/core/gfs_surface.py`) carries `cplflx`, `cplice`
and `use_oceanuv`, all off (GFS v17 runs uncoupled), and the binary64 surface group passes them to
`GFS_surface_composites_pre`, `sfc_diff`, `sfc_ocean` and `sfc_diag` where those launches used to hard-code 0.
Defaults are unchanged. Only the surface-group kernels read them: the `gfs_v17` suite host builds its settings
with all three off (the binary32 group refuses them on), because NSST, the PBL and `GFS_surface_generic_post` do not read them yet, and the NSST
state and its `xlon`/`sinlat` inputs stay in `woof.ocean.nsst`, not in the surface buffer.
The switches also run on Metal; `tests/test_gfs_surface.py` checks the flux switches and the ocean current
against words recorded on CUDA (strict numerics), on either backend.

### Binary32 words of the GFS v17 physics kernels (reference fixtures)

The binary32 routes that GFS v17 runs in fast numerics (the default) on hex and on the WRF route had tolerance
gates only. `components/hex/tests/binary32_words/` now keeps their CUDA words on small inputs, with
`capture.py` to replay and regenerate them:
`nsst.npz` holds NSST's two binary32 routes, `woof.ocean.nsst.run_pass(precision="f32")` and the binary32
pool's `GfsNsstF32` (its pointer-table entry; the direct and box entries that `WOOF_GFS_V17_FAST_FORWARD` or
`GPUWM_FWD_SPEED` select have no words kept), over 4 steps of the two-pass surface loop on 20 generated points (open ocean, a lake, a
partly ocean point, land and a calm point) after a 27-hour binary64 spin-up.
`samf.npz` holds the SAMF chain with `precision="single"` (the SAMFCNV_32BIT deep and shallow kernels) on
the 128 real columns of `tests/data/samf_ccpp` that the binary64 chain is graded on against the Fortran, with
progsigma off and on.
`satmedmf.npz` holds SA-TKE-EDMF's fused entry for `satmedmf_options` `hr4` and `gfs_v17`, each with
`satmedmf_precision` `double` and `single`, on 64 generated columns (the `hr4` binary32 column compiles with
`--use_fast_math`, the `gfs_v17` one with CUDA's accurate binary32 libm).
GSL drag's binary32 words were already kept, as `gsl_drag.npz` in the directory of hex CUDA word fixtures that #1523 added.
The words are fast-numerics words of one card architecture (recorded in each file), so
`tests/test_binary32_words.py` checks them on CUDA cards of that architecture and skips them elsewhere.
Nothing in a forecast changes. The entries still take the one nominal cell spacing they read today (SA-TKE-EDMF's
`dx_dy` with a per-column map factor; SAMF reads the cell area).

## Resuming a hex checkpoint on another woof build

- A hex checkpoint from the column route (`--physics-suite arwen_*`,
  `tempo_edmf` or `--physics`) resumes on the build that wrote it. Another
  build's is refused, naming the engine source files that differ.
- `--restart-other-build` (off by default) goes on from it, moving regions
  included. Fields, shapes, mesh, physics options and the recorded numerics
  mode still have to match; exact mode refuses even with the option. Older
  checkpoints do not record a numerics mode, and the run says so.
- Results may differ from an uninterrupted run. The receipt and later
  checkpoints record both builds and the files that differ.
- A checkpoint from before WOOF 1.2.13 goes on with the settings it ran with,
  and one line says so: the land values it started with, sunshine held
  between radiation calls (`swint_opt = 0`), WRF's sun
  (`solar_generation = wrf_480`), and without the corrections 1.2.13 added
  (GF1, KF2, SA1, TK1, UW1 and the dry-mass keys of WB4). A checkpoint
  it writes later resumes without the option. Where the default convection scheme of the mesh changed as well (regions of 3 to 4 km, meshes
  that reach below 3 km), the refusal names both schemes: give the old one
  with `--physics config_convection_scheme=`.
- A `gfs_v17` checkpoint from before 1.2.13 also goes on with that suite's
  earlier settings where 1.2.13 has a switch for the change
  (`WOOF_GFS_V17_RAD_LID_LAYERS=0`, `WOOF_ICE_SIZE=0`,
  `WOOF_GFS_V17_SEA_DROPLETS=0`, `WOOF_GFS_V17_SAMF_WATER=0`). A value you set
  yourself wins. The changes without a switch are named and stay 1.2.13's.

### SCRIP and ESMF mesh files, and channel-shaped limited areas (opt-in)

`woof hex mesh-export --grid G.grid.nc --scrip G.scrip.nc --esmf G.esmf.nc` writes a hex mesh's cells in the two
formats regridding tools read (ESMF, esmpy, TempestRemap, NCO, CDO), for global and limited-area meshes.
`--mask-field landmask` sets the mask. Checked with ESMF 8.9.1 on a 2,562-cell global mesh and a 477-cell cut of it:
ESMF finds the areas written (3e-6 a cell at worst), and a constant field keeps its value to the last bit both ways
between the hex mesh and a 5-degree grid. Planar meshes are refused.

`woof hex cull --region` also reads `{"kind": "channel", "lat_deg": [SOUTH, NORTH]}`: the band between two parallels
round the whole globe, with the seven boundary rings on both sides (fewer where a parallel is within seven cells of a pole). MPAS-Limited-Area has this shape too; ours is
written from its description, so it is held to the band's area and rings and not to that tool's bytes. Every other
region's cut is unchanged.

## Chemistry, smoke and fire

### Inventory temporal profiles

The annual anthropogenic inventory
(EDGAR v8.1) is scaled by month, day of week and hour of the local day
(`inventory_temporal_profiles = "edgar"`, the default whenever an annual
inventory emits; `"none"` restores the constant annual mean). The profiles
are EDGAR's published ones (Crippa et al. 2020) reduced to ten sector groups
in three latitude bands and mixed per species by its sector shares, since
EDGAR's TOTALS grids carry no sector; the annual total is kept exactly.
Local time is UTC + round(lon/15) h (`"edgar_solar"`: lon/15 h); civil time
zones, daylight saving, per-country profiles and the cell's own sector mix
are not modelled
([docs/public/SMOKE-AND-AIR-QUALITY.md](SMOKE-AND-AIR-QUALITY.md)).

### WRF-Chem gas and aerosol chemistry

each piece held word for word to
WRF's chem code (v4.7.1; the earlier pieces v4.6.1, being re-pinned): RADM2
gas phase, MADE/SORGAM aerosol dynamics, SORGAM initial and boundary
values, equilibrium, Wesely and SORGAM dry deposition, and Fast-TUV
photolysis (`phot_opt = 3`). Under a Grell cumulus scheme, `chem_conv_tr = 1`
runs WRF-Chem's subgrid convective transport of every species of the
package (`grelldrvct`, with `conv_tr_wetscav` updraft wet scavenging), word
for word against WRF v4.8.1, on the WRF route and the hex `wrf_chem` block
(under Grell-Devenyi and Grell 3D, the schemes WRF runs it under, closed on
convtrans_prep's averaged rain; `conv_tr_aqchem = 0` on RADM2SORG). Opt-in
`dust_opt = 4` runs the University of Cologne dust scheme (Shao; WRF v4.8.1
`module_uoc_dust.F`, `module_qf03.F`, `module_soilpsd.F`, public domain) with
`dust_schme` 1, 2 (WRF's default) or 3 (Shao 2001, 2004, 2011), word for word
against a WRF v4.8.1 oracle on CUDA, Metal and the CPU backend, on the WRF
route and the hex `wrf_chem` block. It needs no new data: the top-soil texture
fractions are the run's own SOILCTOP (on hex, each cell's dominant soil
category), the size distributions are the scheme's own coefficients, EROD is
the `chem-dust` geography, and the air-dry soil moisture is the land scheme's
DRYSMC as WRF hands it (Noah: SOILPARM.TBL STAS; RUC: STAS-RUC; Noah-MP: 0,
since WRF never fills Noah's table under Noah-MP; others: the scheme's own
table). UST_T, ROUGH_COR and SMOIS_COR are written, with WRF's carry of the
previous cell's value where a cell assigns none. Two WRF behaviours kept as
WRF has them: the soil moisture clipped to 1 is clipped for the scheme only
(WRF also writes the clip into the land state), and the first cell's carried
diagnostic, undefined in WRF, keeps its previous value. Opt-in
`dmsemis_opt = 1` (on `gocart_simple`) adds WRF-Chem's GOCART DMS ocean
emission (`module_gocart_dmsemis.F`, public domain), word for word against a
WRF v4.8.1 oracle, on the WRF route and the hex `wrf_chem` block. Its
seawater DMS (`DMS_0`, nmol/L, written at the first chem step and carried by
restarts as WRF carries it) comes from WRF-Chem's own file when
`chem_sources` names `wrf-gocart-bg` (record 1 of prep_chem_sources'
`-gocartBG.bin`, or `DMS_0` of `wrfchemi_gocart_bg_d01`; the user's file,
never shipped or fetched, WRF route only), and otherwise from the Wang et al.
(2020) monthly sea-surface DMS climatology (Biogeosciences 17, 5335; CC BY
4.0, doi:10.5281/zenodo.3833233), fetched once on first use and pinned by
size and sha256, for the start month, bilinear over its ocean cells (0 where
no ocean corner, so inland water emits nothing). Anthropogenic emissions (`emiss_opt = 3`)
take EDGAR v8.1 AP inventory frames (CC-BY-4.0), speciated onto RADM2.
The bulk GOCART rows take the same inventory through WRF's `emiss_opt = 6`
arithmetic, and a WRF namelist with `chem_opt = 300, emiss_opt = 6` imports
onto them (BC, OC, SO2, and PM2.5/PM10 split so the PM outputs close on
the inventory); the key-free `anthro_pm` set adds them to
`gocart_primary` and `smoke` for urban PM2.5 and takes EDGAR by default
when `chem_sources` names no inventory. A WRF-Chem namelist that asks for
fire (`biomass_burn_opt` 1-5) on `chem_opt` 1, 2 or 300, or for SORGAM sea
salt (`seas_opt = 2`) on `chem_opt = 2`, is refused by name: WRF would emit
them and those sets do not. Inventory frames are averaged over
each model cell's footprint when the cell is larger than half an
inventory cell (plan:
[docs/dev/URBAN-AEROSOL-PLAN.md](../dev/URBAN-AEROSOL-PLAN.md)).
Opt-in `chem_sources = "cams-reg-ant"` uses the European CAMS-REG-ANT
inventory (0.05 x 0.1 deg, 30-72 N, 30 W-60 E) instead. ECCAD needs a
login and has no download API, so the user downloads the yearly files
into the emission cache under `cams-reg-ant/`. WOOF refuses a run by name
when the files are absent or the domain leaves Europe. CAMS-REG has no
BC/OC fields, so its whole PM2.5 goes to the unspeciated rows. The reader
follows ECCAD's documented format and has not been checked against a
real file.
Wesely's season (winter when the day is below 90 or above 270) reads the
day WRF's chem driver hands dry deposition, `ijulian`: the clock's current
day of year counted from 0, so it advances through the run and a restart
reads the straight run's day. Until December 2026 woof read the run's start
day counted from 1 for the whole run, which kept the start season across
1 April and 29 September and picked the wrong season on runs that start
the day before either edge (31 March or 28 September, a day earlier in
leap years); that change moves chem results on those runs. It is
word for word against WRF v4.8.1's own clock and `module_dep_simple.F`,
step by step, across both season edges, a leap year, the year's end and a
restart (tests/test_chem_wesely_wrf481_clock.py).
Namelists with `chem_opt = 1, 2` import. With `bio_emiss_opt = 1` (opt-in, `[shared]` or the namelist), RADM2 and
RADM2SORG add WRF-Chem's simple Guenther biogenic emissions:
isoprene, terpenes as OLI, other VOCs and soil NO, from the USGS land
class, the lowest level's temperature and the surface sunlight. The
fluxes are recomputed every `bioemdt` minutes, which is WRF's
`stepbioe`. These are WRF's `module_bioemi_simple.F` and
`add_biogenics`, word for word against WRF v4.8.1 (5 cases, every USGS
class, summer and winter factors). WRF adds the biogenic `ket` twice; the
default corrections add it once (`bioemi_ket_added_once`, FQ23) and exact
mode keeps WRF's double add.
The scheme needs USGS land use, and other datasets are refused, because
WRF reads the class number through USGS tables whatever the dataset. It
reads no input data. With `bio_emiss_opt = 3` (opt-in) RADM2 and RADM2SORG
add WRF-Chem's MEGAN v2.04 biogenic emissions instead (`module_bioemi_megan2.F`
with its RADM2 conversion table, then `add_biogenics`): isoprene from the
input's emission factor and the other 137 speciated MEGAN species from its
plant-functional-type fractions, with MEGAN's temperature, light, leaf-area
and leaf-age factors from `T2`, `swdown`, the latitude and the monthly LAI,
temperature and shortwave, into 15 RADM2 rows. It is word for word against
WRF v4.8.1 (6 cases, every month boundary kind and leaf-age branch). It reads
the `wrfbiochemi_d<nn>` file NCAR ACOM's `bio_emiss.exe` writes for the run's
grid, named by `bio_emiss_input`; WOOF neither ships nor fetches that data (it
is distributed behind a registration form with no licence stated). A file for
another grid is refused, and so is `bio_emiss_opt = 3` on the hex route (no
tool writes the input on an MPAS mesh). `bio_emiss_opt = 2` adds BEIS 3.1.4
(`module_bioemi_beis314.F` and `add_biogenics`' BEIS314 case, 13 RADM2 rows)
from the reference emissions of the same kind of file (`SEBIO_*`, `NOAG_*`,
`SLAI`, made from BELD land cover outside WRF-Chem; user-supplied). Its
`getpar` is SMOKE code under an MCNC 2001 copyright that points at a
conditions file WRF does not carry, so the port lives in the optional
WRF-Chem package and runs only with `WOOF_ENABLE_WRFCHEM_PNNL=1`; it is word
for word against WRF v4.8.1 built on glibc 2.43 (8 cases). WRF stops BEIS on
1 January (its `growseason` rejects chem_driver's day 0); WOOF refuses that
day by name. The hex route refuses it. MEGAN-CLM (4) needs WRF's CLM coupling and is refused by
name. Aerosol feedback on radiation
(`aer_ra_feedback`, legacy RRTMG only) uses optical properties, and
multimode aerosol activation uses a solver, both written clean-room from
the published methods and checked black-box. `so2so4_qc_threshold` is an
opt-in guard against nucleation bursts from round-off-sized cloud water;
by default WRF's any-cloud rule applies. Where a WRF routine is not freely
licensed, the default build uses a version written from the published
method. The exact routine is either an explicit opt-in (the PNNL files
under `optional/wrfchem_pnnl`: Abdul-Razzak-Ghan `activate` and the
`mixactivate` column driver, bitwise against WRF v4.7.1, and MOSAIC v1's
aerosol box `mosaic`, its column step (section regridding, nucleation,
coagulation) and its driver layer (set-up, chem-array mapping, dry
deposition, aerosol emissions with sea salt), and CBM-Z's gas phase
(RODAS3, anthropogenic gas emissions), bitwise against WRF v4.8.1 on CUDA
and Metal, run in a forecast by `chem_opt = 7` (the `cbmz_mosaic_4bin`
set, with Wesely and MOSAIC dry deposition and emiss_opt 4 emissions; sea salt and dust not yet) and `chem_opt = 9` (with MOSAIC's activation, cloud chemistry and, under Lin or Morrison-aerosol microphysics, wet scavenging); `WOOF_ENABLE_WRFCHEM_PNNL=1`, never in the wheels), or is generated from
your own WRF tree (`WOOF_WRF_SOURCE`). Not ported yet: WRF's own optics
and the other `chem_opt` packages, which are refused by name. Plan and
licence table:
[docs/chem-coupled-aerosol-roadmap.md](../chem-coupled-aerosol-roadmap.md).
GOCART sulfur (`chem_sets = "gocart_simple"` or `"gocart_lite"`: DMS and
SO2 oxidation to SO4 and MSA, WRF-Chem's GOCART_SIMPLE step, unchanged from
4.7.1 to 4.8.1) runs on the regional route and the hex mesh. Its three
background oxidants (WRF's `backg_oh`, `backg_h2o2`, `backg_no3`) are
prescribed rows filled once at the start, as WRF reads them once into
wrfinput. They come from the CAMS global forecast's OH, H2O2 and NO3 (the
`cams-oxidants` source, ADS key, CC-BY-4.0), averaged over the start day's
eight 3-hourly frames and converted to dry molar mixing ratios. Fetch the
start day from 00Z: `python -m woof.data_store_fetch fetch --source
cams-oxidants --area S,W,N,E --start DAY_00Z --end DAY_21Z`. WRF reads
GEOS-Chem monthly means from `wrfchemi_gocart_bg` instead. A run whose
`chem_sources` lacks the oxidant source is refused by name. Both sets
refused every run before; no other set changes.
WRF-Chem's own oxidant file is an opt-in alternative on the regional route
(`chem_sources = "wrf-gocart-bg"` in place of `cams-oxidants`; naming both
is refused). Put exactly one file in `<chem source cache>/wrf-gocart-bg/`
(`$WOOF_CHEM_SOURCE_CACHE` or `~/.woof/chem-sources`): prep_chem_sources'
`<prefix>-gocartBG.bin` (or its `wrf_gocart_backg` link), or the
`wrfchemi_gocart_bg_d01` that convert_emiss.exe writes from it. WOOF carries
the first onto the run's levels as `chem/convert_emiss.F` does (linear in
log10 pressure against its idealised base-state pressure), word for word
with WRF v4.8.1 (`tools/chem_wrf481_oracle/gocart_bg`). It copies the second
when its shape is the run's. As in WRF, the month is the one prep_chem_sources
wrote, and it is held for the whole run with no time interpolation. The
file's data carry no stated licence, so WOOF neither ships nor fetches them.
The hex mesh refuses this source by name: the file is on a WRF grid.
AFWA turbulence (`afwa_turb_opt`, opt-in) ports WRF 4.8.1
`turbulence_diagnostics`. It writes the Knapp-Ellrod index on the seven AGL
layers and the low-level turbulence index and probabilities, word for word with
the Fortran (`tools/afwa_turb_wrf481_oracle`). WRF never sets `terrain_dx/dy`,
so woof passes 0 and the mountain-wave term is 0
([docs/public/PHYSICS.md](PHYSICS.md) "AFWA turbulence").
AFWA visibility (`afwa_vis_opt`) with chemistry adds the five GOCART dust
bins' extinction word for word with WRF-Chem; smoke is not in it (as in
WRF), so chem runs without dust bins are refused. Icechunk stores name
`PM2_5_DRY`, `PM10`, `DUST_SFC`, `SMOKE_SFC` and `SMOKE_COLUMN` ERA5-style
([docs/public/SMOKE-AND-AIR-QUALITY.md](SMOKE-AND-AIR-QUALITY.md)).
Wildfire smoke (`chem_sets = "smoke"`) takes NOAA's global daily GBBEPx
fire emissions by default (public, no account; Freitas plume rise on its
daily mean fire power, diurnal cycle in local solar time):
`fire_emissions = gbbepx (default) | gfas (recommended; needs ADS key) |
rave-3km`, chosen with `chem_sources`. GFAS (CAMS, global daily since
2003) injects between its own plume bottom and top altitudes; its key
comes from `$ADS_API_KEY` or `~/.adsapirc`, never the repo. `rave-3km`
(North America, hourly) is the North American alternative.
Opt-in `fire_diurnal_profile = "geo_frp"` replaces the fixed solar diurnal
curve by each fire's hourly shape from geostationary fire radiative power
over the same 24 h (GOES-East/West ABI FDC from NOAA's public bucket; MTG,
Himawari and GK-2A only from user-downloaded files, as they need accounts,
and those readers are unverified against real files). The daily total is
kept; fires without a qualifying geostationary profile keep the solar
curve, and `FIRE_DCYCLE` records which each fire used.
`"geo_frp_seen"` also reads the ABI quality mask, so hours hidden by cloud
are filled from the solar curve and reported instead of counting as no fire
(GOES only; the other readers have no mask).
The station scorer can also score `pm25_mass_concentration` and
`pm10_mass_concentration` (AirNow or any neutral AQ table) against
`PM2_5_DRY` / `PM10` at the lowest model level, opt-in through the surface
`variables` list; the default scored variables are unchanged.
`woof.verify.obs.openaq` adds opt-in OpenAQ archive observations (PM and
O3/NO2/SO2/CO, caller-supplied location ids, no API key) with bias, MAE, RMSE,
correlation and 24 h exceedance hit rate. `woof.verify.obs.purpleair` adds
opt-in PurpleAir PM2.5 (read key from env or `~/.config/woof/purpleair.key`,
A/B screen, optional EPA humidity correction; data stays out of the repo,
PurpleAir attribution and terms apply); see
[docs/public/SMOKE-AND-AIR-QUALITY.md](SMOKE-AND-AIR-QUALITY.md).

### Chemistry on the hex mesh

Hex runs select a WRF-Chem species set with
`chem_opt` and the `&chem` options under their WRF names. The WRF column
processes run unchanged on hex columns, bitwise per column against the
regional model: dust, sea salt, dry deposition, vertical mixing, settling,
ageing, wet deposition, optics and GOCART sulfur on its prescribed
background oxidants (also with `chem_in_opt = 0`). RADM2 and RADM2SORG (`chem_opt = 1, 2`)
run there with their emissions, input chemistry, regional boundary
values, fire smoke and plume rise and aerosol feedback on radiation,
also on the MPAS v8.4.2 suite route, except the radiation feedback and
regional boundary values. The GOCART and dust sets (`chem_opt = 300, 401`,
`gocart_primary`, `gocart_lite`) can set the Thompson aerosol numbers
(`aerosol_mp_coupling = "diagnose"`); on the suite route that needs
`mp_thompson_aerosols` and `chem_in_opt = 1`. An MICM
gas-phase option (NCAR MUSICA's Rosenbrock solver) is word-exact to its
oracle; its photolysis is the `j_max` form by default, or a port of NCAR
TUV-x v0.17.0 under `"photolysis": "tuvx"` (input files are fetched,
hash-verified and cached on first use). In the default (corrected) mode on
CUDA and Metal, TUV-x runs on the GPU: the same binary64 expressions as
kernels, with the columns tiled by free device memory. Its rates differ from
the host route's only in the last bits of the math library (within 1e-12
of each column's largest rate against the TUV-x oracle). A chemistry
interval on 1000 cells drops from 20 s to 0.07 s on an A6000 (40,000 cells:
2.2 s) and from 8.7 s to 0.31 s on an M3 Max (40,000 cells: 6.8 s). Exact mode, strict numerics, `WOOF_TUVX_HOST=1` or
`"route": "host"` in the `tuvx` block keep the host route, with glibc's
words. Not every combination of these has been run as a live forecast.

### Fire suppression

Opt-in `fire_suppression = "plan.toml"` adds firefighting to the coupled
WRF-SFIRE fire model (`ifire = 2`; fire-ideal, real cases and `--wrfinput`).
A plan lists time-stamped control lines (hand line, dozer line, road, fuel
break) and fuel treatments, with points in metres or lon/lat and times in
model seconds, the way the ignition lines are written. A line stops spread on
its fire-grid nodes and breaches per node, deterministically: by Wilson's
(1988) firebreak model or by the Andrews & Rothermel (1982) intensity limits
for hand crews and equipment. Treatments swap the fuel category. Burnouts
fire the fire side of a line. Aerial drops set a coverage level (gallons per
100 ft^2): long-term retardant scales the spread rate by the share of the fuel
model's required coverage and is a breachable barrier at full coverage; water,
foam and gel wet the fuel through WRF's moisture damping and dry over time.
Line-building resources (crews, engines, dozers) arrive at a time and build a
line from an anchor at NWCG production rates for the fuel and slope at the
build head; they pause under long flames and stop when overrun.
`woof fire-whatif scenarios.toml` runs a baseline and each scenario (a plan
file or an inline plan, optionally checked against a resource budget) as
independent runs of `fire-ideal` or `go`, and compares them with the
baseline in `whatif.json` and `whatif.nc`: burnt area over time, area saved,
arrival-time delay, heat release, smoke, and line nodes held or breached.
Runs with a plan write `FIRE_SUPP_MASK` and `FIRE_SUPP_BREACH_T` to history. Heat release and smoke fall with the burning,
so the coupled plume responds. No level-set kernel changes. With no plan,
results are byte-identical; exact mode refuses a plan. Details:
[docs/fire-suppression.md](../fire-suppression.md).

### Crown fire (opt-in, non-WRF)

WRF has no crown fire. WRF 4.8.1 sets the canopy fluxes `canhfx` and `canqfx` to zero, and it reads the
canopy rows of the fuel table but never uses them. Opt-in `fire_crown` is a woof extension that fills those
fluxes on the coupled fire grid (`ifire = 2`). It is labelled non-WRF in the namelist docs, in the history
attributes (`FIRE_CROWN_MODEL`, `FIRE_CROWN_WRF`), in the restart setup identity and in the `fire-ideal`
receipt.

- **Initiation.** A node's canopy ignites once:
  - `fire_crown = 1`: when the surface fire-line intensity exceeds Van Wagner's (1977) critical intensity,
    `(0.010 z (460 + 25.9 m))^1.5` kW m-1. `z` is the canopy base height, from the `CANOPY_BASE_HEIGHT` plane
    or `fire_crown_cbh`. `m` is the foliar moisture, `100 fuelmc_c`.
  - `fire_crown = 2`: when the surface heat flux exceeds `hfgl`, the Clark-Coen rule (Clark et al. 2004;
    Coen 2005).
- **Consumption.** WRF's canopy fuel `fci_d` then burns at `fcbr = fci_d / fct`.
- **Release.**
  - Heat is `cmbcnst` per kg of dry canopy fuel.
  - Water is the canopy fuel's moisture `fuelmc_c` plus 0.56 kg of combustion water per kg, as WRF's surface
    flux counts it.
  - The coupler sums the fluxes as it sums the surface fluxes. WRF's crown profile (`fire_crwn_hgt`,
    `fire_ext_crwn`) puts them in the column.
- **Tests.**
  - A host test holds the module to an independent NumPy statement of the equations.
  - The device gates check four things on the fire grid. Crowning starts only where the front's intensity
    exceeds `I0`. The heat released equals the canopy fuel consumed times `cmbcnst`, with or without fire
    substeps. The water released equals the fuel's moisture plus the water of combustion. A restart
    continues the crown fire word for word.
- **Defaults and limits.**
  - With `fire_crown = 0` (the default) nothing is attached, and the fire and atmosphere words are unchanged.
  - Exact mode refuses the option.
  - Canopy burning adds no smoke.
  - The hex fire patch carries it too (`[fire] fire_crown` in `--fire-patch FIRE.toml`; see below).

Details: [docs/fire-crown.md](../fire-crown.md).

### Fire-nest sizing check before the run

A burnt fire-mesh node inside the `fire_boundary_guard` band (8 fire cells by default) raises
`FireBoundaryReached`, and the run stops wherever it has got to. Campaign runs were lost this way after nearly an
hour of compute. The coupled fire (`ifire = 2`) now checks the nest when it builds the fire grid, before the
first step (`woof/sfire_nest_sizing.py`):

- **Rate of spread.** WRF v4.7.1's `fire_ros` head-fire rate, on the model's own per-node fuel coefficients
  (the fuel map at its starting moisture), with the wind along the front at the wind bound and the domain's
  steepest slope upslope. It is capped at 6 m/s as WRF caps it, and the fastest burnable node in the domain sets
  the bound.
- **Wind bound.** `fire_nest_check_wind` (m/s) when positive. Otherwise the starting atmosphere's fastest
  lowest-level wind on the domain, with no reduction to `fire_wind_height`. If the forecast's wind strengthens,
  state its maximum 10 m wind here.
- **Reach.** The rate times the time from each ignition's start to `run_seconds` (or to `fire_const_time`),
  measured beyond the ignition's radius around its line. For `fire_is_real_perim` it is measured beyond the
  observed perimeter (`LFN_HIST`).
- **Action.** If the reach touches the guard band, `fire_nest_check = "warn"` (the default) issues a
  `FireNestSizeWarning` and the run continues. `"refuse"` raises `FireNestTooSmall` before the first step.
  Either way the message gives the nest the fire needs, in atmospheric cells and km, and how many cells to add
  on each side. `"off"` skips the check.

The check only reads: it takes the fire grid's static fields once and writes nothing, so every run's words are
unchanged whichever mode is set. The keys are diagnostic fields (`CONFIG_DIAGNOSTIC_FIELDS`), so a resume may
change them. The bound does not cover firebrand spotting (`fs_firebrand_gen_lim > 0`, noted in the message) or
fuel the moisture model dries after the start. It is host-only code, so it runs the same on CUDA, Metal and the
host backend. Tests: `tests/test_sfire_nest_sizing.py`. They hold the bound to WRF's `fire_ros` port, check that a
fire stopped short of its bound runs clean, and show that a coupled run which died mid-run with
`FireBoundaryReached` is now refused before its first step.

### SFIRE on the hex mesh: a fire patch (in progress, opt-in)

`woof.hex.fire_patch` puts a regular SFIRE fire grid under a region of hex
cells and couples it to the resident hex dycore, two-way. The fire is the
WRF route's SFIRE, called unchanged (`woof.core.sfire.FireState`, and
`woof.core.sfire_atm` for the fire-wind log law and the heat and water
release); only the exchange is new. The fire grid lies on the tangent plane
at the patch centre, in WRF's ideal fire coordinates (metres from the patch's
south-west corner), so ignition lines are written as for a WRF ideal fire.
Once per step, from the step-start state, each cell's wind is fitted to its
edges' normal winds, taken to `fire_wind_height` by WRF's log law and
interpolated linearly onto the fire grid in the triangles of cell centres;
the fire advances; each fire cell's heat and water go whole to the Voronoi
cell holding it (exactly conservative; a fixed-order sum, deterministic);
and WRF's exponential (or truncated-Gaussian) release turns them into theta
and qv tendencies, held through every RK stage of the step as WRF holds
RTHFRTEN and RQVFRTEN. With no patch nothing is imported or launched, and a
patch with `fire_atm_feedback = 0` leaves every atmosphere word as the run
without one. Phase 1 is a Python API with an idealised case
(`woof.verify.cases.hex_fire_patch`: flat ground, constant fuel, CUDA, one
card, fixed step, no restart). Its oracle is the WRF route on the same fire
grid (an ARW twin in the same fire-grid wind): the same fire cells burn,
one-way and coupled (measured on CUDA: identical burnt cells and head after
two minutes), and the columns receive the fire's power and water to 2e-4. Everything
phase 1 does not carry (fuel-moisture model, terrain, real fuel, crown fire,
spotting, suppression, smoke, limited-area meshes) is refused by name.

On the forecast door: `woof hex forecast --fire-patch FIRE.toml` (opt-in) runs
the patch on the MPAS suite route (the hex default physics), one card
(CUDA, or Metal through the hex lane's translation), fixed step.
The TOML has two tables. `[fire_patch]` places the fire grid:
`centre_lat`, `centre_lon`, `nx`, `ny`, `dx`, and optionally `dy` (default
`dx`) and `z0` (the roughness for the fire-wind log law, default 0.1 m).
`[fire]` holds WRF's &fire namelist keys, with `ifire = 2`. On this route the
fire's heat joins the physics theta source (MPAS's `tend_rtheta_physics`), as
WRF adds RTHFRTEN to the physics forcing. So the resolved forcing that GF and
New Tiedtke read (`rthdynten`) stays the dynamics alone. The water goes into
the transport's qv tendency.
- The fire grid is written to `fire-patch.nc` at the history cadence, under
  WRF's SFIRE names (`LFN`, `TIGN_G`, `FUEL_FRAC`, `FGRNHFX`, ... with
  `FXLAT`/`FXLONG`). Its receipt is `fire-patch-receipt.json`.
- `--checkpoint-hours` carries the fire grid word for word, and
  `--restart-from` continues it. On CUDA a run resumed at 1 h is bitwise the
  straight run, in both the atmosphere history and the fire grid. With
  `fire_atm_feedback = 0` the atmosphere words are those of the run without
  a patch.
- A resume whose `--fire-patch` differs from the checkpoint's is refused,
  naming each differing key. So is a resume that drops the flag, and one that
  adds a patch to a checkpoint without one.
- Refused by name: the other forecast routes, ranks and moving regions, local
  and adaptive time steps, `--dfi-opt` and native-file restarts. Phase 1's
  refusals still hold: terrain under the patch, real fuel, the fuel-moisture
  model, spotting and limited-area meshes.
- Crown fire (opt-in, non-WRF): `[fire] fire_crown = 1` (Van Wagner 1977,
  with `fire_crown_cbh` as the canopy base height; the patch has no
  `CANOPY_BASE_HEIGHT` plane) or `2` (the `hfgl` heat-flux threshold) runs
  the WRF route's crown model (`woof.core.sfire_crown`) on the fire grid. Its
  canopy fluxes are summed into the owner cells as the ground fluxes are and
  handed to WRF's crown release (`fire_crwn_hgt`, `fire_ext_crwn`) as
  CANHFX/CANQFX. The crown fields travel in the checkpoint; a resume with
  another `fire_crown` is refused by name. `fire-patch-receipt.json`
  (`non_wrf.fire_crown`, `crowned_fire_cells`, `canopy_power_w`) and
  `fire-patch.nc` (`FIRE_CROWN_TIGN`, `FIRE_CROWN_FUEL`, attributes
  `FIRE_CROWN_MODEL` and `FIRE_CROWN_WRF`) carry the non-WRF label. Physics
  mode exact refuses it. With `fire_crown = 0` (the default) nothing is
  attached, and every atmosphere and fire word is unchanged.
- Smoke (opt-in, WRF's `tracer_opt = 3`): `[fire] fire_smoke = true` emits
  WRF-SFIRE's bulk smoke into the WRF route's own `fire_smoke` row. The row
  comes from `--chemistry-config` with a `wrf_chem` block whose `chem_sets` is
  `sfire_smoke` (or `sfire_smoke_mixed`, which adds the PBL mixing), in ug per
  kg of dry air, transported by the hex scalar transport. Each step, after the
  fire advances and before the step's transport (where WRF's fire driver calls
  `add_fire_tracer_emissions`), each owner cell takes its fire cells' consumed
  fuel `burnt_area_dt * fgip` times `dx_f dy_f / areaCell` (WRF's `avgw`, as for
  the heat) times `fire_tracer_smoke`, divided by `rho dz8w`. It goes into the
  first layer (`fire_smk_scheme = 0`) or by the WRF route's conserved
  truncated Gaussian (`1`, with `fire_smk_peak`, `fire_smk_ext`,
  `fire_tg_ub`), and is converted once to ug/kg dry air, as the WRF route's
  `emission.sfire` does. As in WRF, `fire_atm_feedback` does not scale it. The
  chemistry's `SFIRE_SMOKE_FUEL_SOURCE`/`_INJECTED`/`_EMITTED` records and its
  ledger (`emitted`) take the same mass. `fire-patch-receipt.json` adds
  `smoke` (`fuel_source_kg`, `injected_kg`), and the accumulators travel in
  the checkpoint. The two come as a pair: `fire_smoke = true` without the
  smoke row, or the smoke row without `fire_smoke = true` (its only source is
  the patch), is refused by name. The hex WOOF-physics route refuses the
  `sfire_smoke` sets. Measured on CUDA: the smoke is passive (every other
  atmosphere word and every fire-grid word is the smoke-off run's), and the
  row holds `fire_tracer_smoke` times the consumed fuel mass. With
  `fire_smoke = false` (the default) nothing is emitted and every word is
  unchanged.

## Coupled components (hydrology, ocean, sea ice, land ice)

### WRF-Hydro and NEMO coupling, as explicit opt-ins

Both are under
`optional/` and are never in the wheels, because their licences (UCAR
WRF-Hydro, CeCILL NEMO) are not ones the default build carries.
`WOOF_ENABLE_WRF_HYDRO=1` and `WOOF_ENABLE_NEMO=1` turn them on.
- WRF-Hydro: Noah and Noah-MP under `WRF_HYDRO`, the transfer between the
  land-model grid and the routing grid, subsurface and overland routing,
  Muskingum-Cunge and diffusive-wave channels, the groundwater bucket,
  level-pool reservoirs and `hydro.namelist`. Each piece is bitwise against
  WRF 4.7.1's `hydro/`, and the routing against WRF 4.8.1's where they
  differ (the next item).
  Also ported: the 2-D groundwater model (`GWBASESWCRT = 3`),
  `rt_option = 2`, reservoir `lake_option 3` (on the diffusive wave and on
  Route_Link reaches), Route_Link reaches and their compound channels
  (`compound_channel`), `IMPERV_ADJ` (impervious retention depth) and
  `UDMP_OPT = 1`, the National Water Model's user-defined mapping
  (udmap_file's spatial weights, drive_CHANNEL_RSL and the NHDPlus bucket
  with `GWBASESWCRT` 1 or 4 and `bucket_loss`, bitwise against WRF
  4.8.1's and 4.7.1's `hydro/`; as in WRF, each udmap_file entry lands one
  routing cell north-east of its index under the WRF coupling) with
  streamflow nudging (`&NUDGING_nlist`, with or without temporal and bias
  persistence and its `nudgingLastObs` files, bitwise against WRF 4.8.1
  built with `WRF_HYDRO_NUDGING`) and WRF 4.8.1's `diversions_file`. It is
  wired into the forecast route (`--wrf-hydro`, `[wrf_hydro]`), and into
  hex through a conservative cell-to-routing-grid exchange. Unported
  `hydro.namelist` options are refused by name.
- Restarts of the coupled routing, on the WRF route. A woof checkpoint
  (`restart_interval_s > 0`) carries the exchange planes and every array the
  routing keeps between coupling calls, under `wrf_hydro/`, with the
  routing's clocks and counters. A resumed forecast takes the same words as
  one never stopped (on CUDA and on the host). A resume is refused by name
  when the checkpoint's WRF-Hydro tree, routing options, grids, steps, start
  or static domain differ from the run's. It is also refused when a
  checkpoint with routing state resumes a run without `--wrf-hydro`, and
  when one without it resumes a coupled run whose `hydro.namelist` names no
  `RESTART_FILE`. WRF-Hydro's own restart works as WRF-Hydro does it. Every
  `rst_dt` minutes (with `rst_dt <= 0`, at 00:00 on the first of a month)
  the run writes `HYDRO_RST.<date>_DOMAIN<igrid>` into the output directory.
  A `RESTART_FILE` is read at the start, with `rst_typ`, `GW_RESTART` and
  `RSTRT_SWC` as WRF-Hydro reads them. Files written and runs restarted from
  the Fortran's files are bitwise against WRF 4.7.1's and 4.8.1's
  `hydro/` (gridded and Route_Link channels, lakes, the bucket, the 2-D
  aquifer, lake_option 3). `rst_bi_in`/`rst_bi_out = 1` (per-process binary
  files), WRF restart (`wrfrst`) warm starts with `--wrf-hydro` and hex
  checkpoints with WRF-Hydro stay refused. Checkpoints of runs without
  `--wrf-hydro` are unchanged.
- The routing follows WRF 4.8.1's `hydro/` by default
  (`--wrf-hydro-version wrf_481`, `[wrf_hydro] version = "wrf_481"`,
  `WOOF_WRF_HYDRO_VERSION`; the default since 2026-12-23, by user
  decision). Only one routed word differs from 4.7.1: on Route_Link reaches
  (`channel_option` 1 or 2) a lake's reservoir reach passes its outflow
  downstream. WRF 4.7.1 overwrites that outflow with zero, so the lake's
  water never leaves it (a WRF 4.7.1 quirk, fixed upstream in 4.8.1).
  4.8.1 also reads an empty `diversions_file`. A named one is refused,
  because diversions act only under `UDMP_OPT = 1`. `--wrf-hydro-version
  wrf_471` keeps WRF 4.7.1's words, word for word (the default before
  2026-12-23). Runs without `--wrf-hydro`, and coupled runs without
  Route_Link lakes, are unchanged. Graded bitwise against WRF 4.8.1's
  `hydro/` compiled whole (reach routing and the coupled reach variants,
  which run on the default).
- Hex's cell-to-grid exchange runs on the GPU by default. The overlap
  weights stay on the device and nothing goes through the host at the LSM
  step. Its words match the host route's on the same machine: it sums in
  scipy's order and copies that host's use of FMA.
  `--no-wrf-hydro-gpu-exchange` (`[wrf_hydro] gpu_exchange = false`) keeps
  the host route, which also runs, with a log line, when there is no GPU
  backend. Measured on a 128x128 1-km LSM grid with a 96k-cell
  hex mesh: on pb the exchange went from 230 ms (host) to 0.4 ms (A6000),
  and the whole coupling cycle from 528 to 196 ms. On the M3 Max it went
  from 15-27 ms to 4 ms; there the routing (about 650 ms) dominates.
- Hex's MPAS v8.4.2 suite route (the default) couples WRF-Hydro to Noah
  (`config_lsm_scheme = 'sf_noah'` on hex-cuda) with the same `--wrf-hydro`,
  on CUDA and on Metal (the facade translates the WRF_HYDRO build as it
  does the default one).
  MPAS ships WRF's Noah with its `#ifdef WRF_HYDRO` blocks, so the route's
  Noah port has a WRF_HYDRO build, compiled only for a coupled run: the
  ponded head joins the water offered for infiltration, the infiltration
  excess and soil drainage go to the routing, and the bottom layer's surplus
  is pushed back up the profile. Graded word for word against WRF's
  `lsm` built `-DWRF_HYDRO` (the WRF Noah oracle's 80 columns, five ponded
  heads); the plain build stays word for word MPAS's. After the land
  surface, on the land surface's steps, the owned cells exchange with the
  routing through the cell-to-grid exchange above. On the same cells and
  columns the coupled loop matches the WOOF column route's (WRF's Noah)
  word for word over the first cycle and conserves water as that route
  does. After that the routes carry the port's one known difference
  from WRF's `lsm` (GRDFLX, at most 2 ulp on one oracle column). Refused by name:
  Noah-MP (its hooks are on the WOOF column route), MPAS's Fortran land
  slot, `config_pbl_interval`, restarts, checkpoints, moving regions,
  same-host ranks, local time stepping and DA cycling. On both hex routes,
  a mesh stored in binary32 is accepted when its areaCell agrees with
  its cell polygons to within what its stored vertices and areas can
  resolve. Binary64 meshes are held to FP32 rounding, as before.
- NEMO 5.0.2: the equation of state, TKE mixing, vertical and lateral
  tracer diffusion, FCT advection and solar penetration. A coupled column
  ocean is driven by WRF's ocean-coupler exchange (SST only for now); a
  step splits at the coupling time on adaptive clocks.
- Details: [docs/coupling/WRF-HYDRO-NEMO.md](../coupling/WRF-HYDRO-NEMO.md).

### Flood and river routing schemes (opt-in)

Woof reference implementations of distributed hydrology and flood-routing schemes, under `woof/hex/flood/`.
They are host-built networks with device kernels (CUDA and Metal), and nothing in a default run uses them.

- CREST (`woof.hex.flood.crest.Crest`): EF5's CREST water balance with its kinematic-wave and linear-reservoir
  routing, from HyDROSLab/EF5 d71621b9 (public domain, the Unlicense). It runs on the shared D8 network
  (`woof.hex.flood.d8.D8Grid`: EF5's basin carving, node order and geometry). Exact mode is word-exact against a
  g++ build of EF5 on synthetic grids. Correct mode, the default, carries CREST-C1 (linear routing writes a
  discharge), CREST-C2 (the hillslope interflow discharge in mm/s, not mm/h), CREST-C3 (a linear channel
  cell's depth includes the water that reached it) and CREST-C4 (the kinematic cell equation solved to
  convergence: EF5 stops its Newton solve at an absolute residual of 0.01 m, so a step that brings a cell less
  than 1 cm of water, a few mm in 5 minutes, routes nothing and loses it; correct mode keeps the routed volume to
  float rounding). Refused by name: snow17, SAC-SMA, HyMOD, HP, dams and calibration (DREAM, ARS).
- Diffusive-wave channel routing on a reach network
  (`woof.hex.flood.diffusive_wave.DiffusiveWaveNetwork`): a port of
  `diffnw` from NOAA-OWP/t-route's `src/kernel/diffusive/diffusive.f90`
  (Apache-2.0, pin `12a8eae0cdfed437143c590659fa7077605a5e70`), with its
  synthetic trapezoid and compound-floodplain cross sections, adaptive
  internal step and normal-depth or given-depth outlet. One step is one
  `diffnw` call; state stays on the device.
  - Exact mode gives the words of a gfortran `-O2` build of the pinned file
    on x86-64 (`tools/flood_oracle/diffusive_wave`). It refuses networks
    where the source reads a word it never wrote (a reach longer than the
    last reach) or shares one given-depth series between outlets.
  - Correct mode (the default) fixes three things: C1, each reach's
    initial water surface is floored at its own bottom node, not at a node
    of the last reach; C2, the first outlet depth uses `abs(Q)` as later
    steps do; C3, a given outlet depth is added to each outlet's own bed.
  - CUDA and Metal (binary64 soft-float) are word-exact with the oracle,
    as is the host lane. One block walks the topological levels, one
    thread per reach.
  - Not ported, refused by name: natural bathymetry, the refactored
    hydrofabric crosswalk, streamflow data assimilation, the upstream
    boundary series (`ubcd`) and time series with more than one row inside
    a step.
- HAND inundation (`woof.hex.flood.hand.Hand`): height above nearest drainage on the D8 network, and two depth
  methods. The EF5 method (`depth_power_law`) is from HyDROSLab/EF5 d71621b9 `SimpleInundation` (public domain,
  the Unlicense): depth = max(alpha Q^beta - HAND, 0) at the drainage cell. The FIM method
  (`depth_rating_curve`) is the numeric core of NOAA-OWP/inundation-mapping afce9e4e `tools/inundation.py`
  (Apache-2.0): rating-curve stage by `np.interp`, then depth = stage - HAND, kept from 0.03048 m. Exact mode is
  word-exact against a g++ build of EF5 and against FIM's numpy core on x86-64, on synthetic grids. Correct mode,
  the default, carries HAND-C1 (a path that meets no channel has no HAND and stays dry), HAND-C2 (a negative
  discharge counts as none) and HAND-C3 (a NaN discharge gives no stage on a one-point curve). HAND is computed
  on the device; both depth methods run on CUDA and Metal with no host copies when given device inputs. Not ported: EF5's
  `vcinundation`, EF5's parameter grids, FIM's int16 rasters, raster I/O and mosaicking.
- Local-inertial 2-D floodplain routing on a regular raster
  (`woof.hex.flood.local_inertial.LocalInertial`): woof's own code,
  written from Bates, Horritt and Fewtrell (2010, J. Hydrol. 387, eqs. 3,
  11 and 14) and de Almeida et al. (2012, WRR 48, W05528). No LISFLOOD-FP
  or other GPL source was used. It takes a DEM, Manning n, a mask and
  a per-cell source rate in m/s. Edges are closed, or free outflow at a
  given normal-depth slope. Each `step(source, dt)` runs eq. (14)
  substeps until `dt`, as one single-block launch with no host read.
  - Exact mode is the 2010 equations as published (theta = 1, no depth
    limiter). Correct mode (the default) adds CI1, de Almeida's
    q-centred theta weighting (theta 0.7), and CI2, which limits outflow
    to the cell's water so depth never goes negative. There is no CI3.
  - float32 and float64. On CUDA, Metal (binary64 soft-float) and the
    host lane, both modes give the words of woof's NumPy reference
    (`HostReference`). Sums run in a fixed order and use no atomics.
  - Limitations: one block per raster, so it suits test rasters and
    coupling tiles, not a large multi-block domain. Thin sheet flow on
    steep slopes (1 %) oscillates, a known limit of the scheme. Free
    outflow is on raster edges only.
- On hex (`--flood-routing FLOOD.toml`, `woof hex forecast`, WOOF column
  route; `woof.flood_route`, `woof.hex.flood_hex`): after each land-surface
  call the step's surface and underground runoff (`sfcrunoff`, `udrunoff`)
  goes to a routing grid through the conservative cell-to-grid exchange of
  WRF-Hydro on hex, on the device, and drives one scheme: CREST's routing,
  the local-inertial floodplain (surface runoff only; the underground
  runoff leaves the domain) or the diffusive-wave network
  (`[flood_routing]` names the scheme, the domain file and the mode; the
  domain variables are listed in `woof.hex.flood_schemes`). The routing is
  one-way, so the atmosphere's words do not change; the grid's fields are
  written every `output_interval_minutes`. `hand = true` adds HAND
  inundation after each crest or diffusive-wave step: EF5's power law on
  CREST's D8 discharge, or FIM's rating curves per catchment read at a
  network node or cell (`woof.hex.flood_schemes.HandLayer`), written as
  `inundation_depth_m`. Off by default: without the flag
  nothing attaches. Refused by name: ensembles, local time stepping,
  same-host rank runs, checkpoints and restarts, and the MPAS suite route.

### Noah-MP follows WRF 4.7.1's submodule (e5c0859), at the user's request

This is not a default change: the default
`noahmp_snow_age = "wrf_470"` already ages snow at night as e5c0859 does,
the glacier energy integrals already use the glacier column's own heat
capacity, and e5c0859's other edits are dead in WRF or arithmetic-neutral.
`noahmp_snow_age = "wrf_461"` keeps WRF 4.6.1's daytime-only aging.

### Per-cell spacing for cumulus schemes on hex meshes (opt-in)

`--physics cumulus_cell_dx=true` gives eight cumulus schemes (`cu_physics` 1, 5, 7, 10, 11, 14, 96, 99)
each cell's own spacing on a graded mesh, where they otherwise read the mesh's one nominal `dx`. Off by
default, refused in exact mode. A column gives the words of a run whose `dx` is that cell's spacing.
New SAS (96) needs `nsas_dx_factor=1` with it and Grell-3D (5) `ishallow=1`: without them they read no spacing.
MPAS v8.4.2 gives Kain-Fritsch each cell's spacing, so on a graded mesh the default (one `dx`) differs from MPAS
there; the other seven are not in MPAS.
Details: [mpas-seam.md](../mpas-seam.md).

### Per-cell spacing for the orographic drag on hex meshes (on by default, changes results)

On a graded mesh the column seam's YSU and GSL drags (`gwd_opt` 1 and 3) read each cell's own spacing, as MPAS
v8.4.2's do. Before, they read the mesh's finest spacing in every cell. The YSU stress goes as 1/dx, so it was
too strong in coarse cells; the GSL drag's large-scale and blocking parts, off at 3 km, were off everywhere on a
mesh with 3 km cells. `physics_cell_dx = false` gives the old drag.

| run | drag's spacing |
|---|---|
| MPAS suites (`mesoscale_reference`, `convection_permitting`, `hrrrv5`) | each cell's, before and now |
| plain `--physics-suite arwen_mpas_column` | each cell's, before and now (MPAS's own drag) |
| the same with any `--physics` option (the general column path), graded mesh | was the finest; now each cell's |
| `rrfs_v2_dev`, `rrfs_v2_tempo_candidate`, `tempo_edmf` (GSL drag), graded mesh | was the finest; now each cell's |
| `gfs_v17` | each cell's, before and now (its own drag) |
| all of these on a uniform mesh | same words as before |
| WRF route | one `dx`, same words as before |

Correct and exact mode do the same. A checkpoint whose drag read the other spacing is refused by name.

One case, 12 h over the Colorado Rockies, cells of 3.3-21.8 km, 3,258 mountain cells, `gwd_opt = 1`, CUDA;
MPAS is the port of MPAS's own drag:

| cell size | first-call stress, N/m²: MPAS / one spacing / each cell's | wind in the lowest 500 m, hours 6-12, m/s: same order |
|---|---|---|
| under 3.5 km | 3.23 / 3.92 / 3.24 | 4.11 / 3.72 / 4.09 |
| 3.5-5 km | 4.36 / 6.07 / 4.36 | 4.40 / 3.82 / 4.38 |
| 5-8 km | 3.42 / 6.46 / 3.43 | 4.80 / 3.90 / 4.77 |
| 8-12 km | 2.19 / 7.16 / 2.19 | 5.69 / 4.07 / 5.66 |
| 12-16 km | 1.44 / 6.48 / 1.44 | 6.16 / 3.77 / 6.19 |

The same case for 6 h with the GSL drag. MPAS is the port of MPAS's own GSL drag, run in its place:

| cell size | first-call stress, N/m²: MPAS / one spacing / each cell's | wind error against MPAS in the lowest 500 m, hours 3-6, m/s: one spacing / each cell's | the same at 10 m |
|---|---|---|---|
| under 3.5 km | 0.108 / 0.072 / 0.079 | 0.27 / 0.24 | 0.30 / 0.33 |
| 3.5-5 km | 0.114 / 0.081 / 0.094 | 0.36 / 0.35 | 0.46 / 0.55 |
| 5-8 km | 0.153 / 0.101 / 0.136 | 0.52 / 0.47 | 0.57 / 0.61 |
| 8-12 km | 0.224 / 0.127 / 0.206 | 0.96 / 0.76 | 1.16 / 1.04 |
| 12-16 km | 0.172 / 0.098 / 0.147 | 1.04 / 0.79 | 1.37 / 1.11 |

The stress moves towards MPAS's in every size. The 10 m wind in cells under 8 km moves slightly away from it.
The two GSL codes are not the same: MPAS v8.4.2 no longer reduces the small-scale and turbulent form drag with
the spacing, and WRF's, which this seam runs, does between 12 and 1 km.

Each is one case, compared with MPAS's drag, not with observations.
Details: [mpas-seam.md](../mpas-seam.md).

### Land-type moisture for slab and Pleim-Xiu on hex (default change)

On the hex column route the slab (`sf_surface_physics = 1`) and Pleim-Xiu (`7`) land surfaces ran with a moisture
availability of 1, a wet surface, in every cell. In correct and exact mode they now take each land type's own value
from LANDUSE.TBL for the season, as WRF does, so before this an exact run with them was not WRF's. The values match
WRF 4.8.1's own `landuse_init` word for word for every MODIS category, both seasons and both hemispheres, sea ice
included; snow does not change them there either. WRF picks the season by the domain's centre latitude, hex by each
cell's. In correct mode `--physics landuse_mavail=false` goes back; exact mode refuses it. Runs with other land
surfaces do not change.

First hour of a summer case (5 km, 149 levels, 3,531 cells, start 18 UTC, CUDA), mean over the mesh:

| land surface | evaporation before | now |
|---|---|---|
| slab | 1.47 mm | 0.57 mm |
| Pleim-Xiu | 2.36 mm | 0.68 mm |
| Pleim-Xiu, `pxlsm_smois_init = 0` | not run | 0.32 mm |
| Noah-MP, for comparison | 0.16 mm | 0.16 mm |

Both still evaporate more than Noah-MP there. For Pleim-Xiu about two thirds of the excess comes from
`pxlsm_smois_init = 1`, WRF's default, which replaces the init's soil moisture on the first step by one computed
from the land type. Set it to 0 when the init has soil moisture you trust, such as GFS's or a land analysis. One
case and one hour; not compared with observations.

A checkpoint written before this goes on with its 1, in exact mode too, and says so in one line. Where its build's
version or engine source files differ from this one's it also needs `--restart-other-build`, which exact mode refuses. A
checkpoint that contradicts a named `landuse_mavail` is refused (on several cards without naming the key), and a run
started with the key resumes with the same key.

### Per-cell spacing for the surface-layer gust on hex meshes (on by default in correct mode, changes results)

On a graded mesh in correct mode the subgrid gust of the MM5, revised MM5, MYNN and Pleim-Xiu surface layers reads
each cell's own spacing on the column route, the plain `arwen_mpas_column` suite included.
`--physics physics_cell_dx=false` gives the mesh's finest spacing everywhere, as before, and moves the orographic drag
back too. The plain suite has no exact way back in correct mode: any `--physics` option puts it on the general column
path, where `false` also gives one spacing to the drag, which read each cell's before. A checkpoint of the plain suite
does not resume with the key. Exact mode and `pbl3d_opt = 1` keep one spacing. One spacing
is what WRF passes these schemes, on its uniform grid; `physics_cell_dx=true` gives exact mode each cell's, as MPAS does. A checkpoint
written before this comes from another woof build, so it needs `--restart-other-build` and correct mode. It then goes on
with one spacing and says so in one line. The gust is 0 up to 5 km and grows with the spacing (0.32 m/s at 10 km, 0.46 m/s
at 20 km), so on a mesh with 3 km cells it is otherwise 0 everywhere. MPAS v8.4.2 passes its surface layers each
cell's spacing; Pleim-Xiu is not in MPAS.
In the 12 h Rockies case above (a winter night) it changed the mean 10 m wind of no cell size by more than 0.015 m/s.

### Per-cell spacing for the MYNN boundary layer on hex meshes (on by default in correct mode, changes results)

By the same rule and the same switch MYNN (`bl_pbl_physics = 5`) reads each cell's own spacing, as MPAS v8.4.2
does: its scale-aware weights, plume widths and count, the 3 to 12 km taper of its mass flux, its TKE decay
time and, in the `gsd_41` version, the length its subgrid cloud uses. With one spacing, coarse cells get a fine cell's plumes. In the Rockies case
above (6 h of a winter night, with little convection) MYNN and the gust together changed the mean 10 m wind of no cell size by more than
0.002 m/s. With `pbl3d_opt = 1`, whose TKE step reads one spacing, MYNN and the gust keep one too, and
`physics_cell_dx=true` is refused.

A daytime case, 6 h from local noon in July on the same Rockies mesh (cells of 3.3-21.8 km), mean
sensible heat flux 220-350 W/m2, a 1.7-2.6 km deep boundary layer and convective rain, shows no clear effect either. "Noise" is the same run with
its one spacing changed by a millionth. Root-mean-square change from the run with one spacing, hourly over the 6 h:

| cells | 10 m wind, m/s: gust and MYNN / noise | 2 m temperature, K | boundary-layer height, m |
|---|---|---|---|
| under 3.5 km | 0.47 / 0.42 | 0.40 / 0.35 | 190 / 171 |
| 3.5-5 km | 0.44 / 0.41 | 0.42 / 0.40 | 202 / 221 |
| 5-8 km | 0.40 / 0.36 | 0.42 / 0.39 | 212 / 203 |
| 8-12 km | 0.30 / 0.24 | 0.36 / 0.29 | 147 / 118 |
| 12-16 km | 0.21 / 0.18 | 0.28 / 0.23 | 159 / 127 |

Most changes are 5 to 25 % larger than the one noise run's. The means move little and with no pattern in the cell size:
the 10 m wind by at most 0.022 m/s, the heat flux by 0.4 W/m2, the 2 m temperature by 0.034 K, the boundary-layer
height by 17 m (under 3.5 km, where the spacing hardly changes; noise 5 m). MPAS's own MYNN and surface layer, run
with each cell's spacing and with 3 km everywhere, do the same: up to 1.6 times their noise, means within 0.004 m/s
and 3 m. With one noise run, a small effect cannot be ruled out.

### Blowing-snow sublimation (opt-in, not WRF)

`blowing_snow = "dery-yau"` adds the Dery and Yau (2001, 2002) column
sublimation of drifting snow, with the Li and Pomeroy (1997) wind threshold,
after the Noah-MP call. One hook in the physics driver serves the WRF route
and hex R1 (`--physics blowing_snow=dery-yau`). The mass comes off the top
snow layer and enters the air through `qfx`/`lh`/`hfx` before the PBL; the
total is in `acbssub`. It is woof's own code, written from the papers, and
runs in one GPU launch on CUDA and Metal. It is off by default (no word
changes), refused in exact mode and with any land surface but Noah-MP.
Limitations: the 2002 paper gives no value for its saltation normaliser U',
so the fit runs at its reference threshold; there is no horizontal transport
(PBSM); `acbssub` is not in history or restart files. Details:
[CONFIGURATION.md](CONFIGURATION.md#blowing-snow-sublimation-opt-in-not-wrf).

### MPAS-Ocean, MPAS-Seaice and MALI land ice

ported a piece at a time,
each word-exact to MPAS v8.4.2 on CUDA and Metal (RKIND 4 and 8 unless
noted), behind the MPAS coupling spine (`woof hex ice verify` and
friends). So far:
- MPAS-Ocean: the equation of state and freezing temperature,
  diagnostics, pressure gradient and horizontal mixing, momentum and
  thickness tendencies, tracer tendencies, monotone tracer advection,
  implicit vertical mixing, vertical transport velocity, the
  split-explicit barotropic stage and whole split-explicit step, the
  RK4 integrator (`config_time_integrator = 'RK4'`: four stages with
  substep diagnostics, GM and Redi, CVMix/KPP at RKIND 8, the
  barotropic-mode filter), the frequency-filtered thickness (z-tilde,
  `config_use_freq_filtered_thickness` with its restoring and del2
  mixing, on the split-explicit and RK4 integrators), the tracer
  packages for the active and debug tracers (surface restoring with the
  monthly salinity restoring, interior restoring, exponential decay,
  ideal age, TTD), ohlmann00 short-wave absorption, the tanh vertical
  mixing coefficients and the debug tracers' implicit mixing (the
  integrators still refuse the debug tracers), the del2 and del4
  tensor horizontal momentum mixing (`mpas_tensor_operations`; the
  integrators need the mesh's edge normal and tangent vectors in the
  pool),
  the init mode's shared machinery (vertical grids, partial bottom
  cells, cell markers, mesh scaling) and its baroclinic_channel,
  lock_exchange, overflow, internal_waves, sea_mount, soma and ziso
  setups, the Haney-number (rx1) constrained vertical grid under land
  ice and the Haney number itself, the isomip_plus setup (its
  topography file's bilinear interpolation, the sea surface and land
  ice pressure balanced from the top density, the sea surface or the
  land ice pressure, the restoring, evaporation and Coriolis fields; the
  topography read by `stream_io_v842.read_isomip_plus_topography`; the
  oracle cases use a synthetic geometry, never the ISOMIP+ file),
  forward mode (clock on `config_calendar_type`'s calendar, the 365-day
  `gregorian_noleap` by default or `gregorian`; cold start, N steps,
  bitwise restart), and frazil
  ice formation (`config_use_frazil_ice_formation`, off by default as in
  v8.4.2's Registry: open ocean and under land ice, its tendencies, the
  accumulated mass and the surface pressure; standalone and over forward
  steps, in fast and strict numerics), and the land-ice fluxes
  (`config_land_ice_flux_mode` 'standalone' and 'coupled', off by default:
  ISOMIP, Jenkins and HollandJenkins melt, the Holland and Jenkins (1999)
  advection-diffusion fluxes, the top drag, the boundary layer, the thickness,
  velocity and tracer forcing, the effective density in land ice and the
  coupler's land-ice means; standalone, in the diagnostics and over forward
  steps; HollandJenkins's transfer velocity has its friction velocity by
  default, `woof_land_ice_hj_transfer_velocity`, and the
  advection-diffusion fluxes, which v8.4.2 cannot run, need
  `woof_land_ice_hj99_advdiff = 'run'` in exact mode), and the Gent-McWilliams
  bolus velocity (`ocn_gm_compute_Bolus_velocity`: isoneutral slopes,
  their smoothing and tapering, `k33`, the stream function's solve) and
  Redi isoneutral mixing (`ocn_tracer_hmix_redi_tend`'s three horizontal
  terms, and `k33` in the vertical diffusivity, which v8.4.2 adds without
  `config_Redi_kappa`; `woof_redi_k33 = 'kappa'` scales it), standalone,
  in the split-explicit step (GM before the implicit mixing and after the
  last diagnostics, the bolus velocity in the transport, Redi in the
  tracer tendency, `ocn_reconstruct_gm_vectors`) and over forward steps
  (the cold start's bolus transport); off by default; and CVMix's
  vertical mixing coefficients (`ocn_vmix_coefs_cvmix_build` with CVMix
  v0.84-beta: KPP's boundary layer, SimpleShapes and MatchBoth
  diffusivities and non-local flux, Pacanowski-Philander or KPP shear,
  convection, the background) in the implicit vertical mixing, at RKIND 8
  only (v8.4.2 does not compile CVMix at RKIND 4), standalone, in the
  split-explicit step and over forward steps on uniform and
  variable-resolution meshes, with KPP's input fields
  (`ocn_compute_KPP_input_fields`) and non-local flux
  (`ocn_tracer_nonlocalflux_tend`) in the tracer tendency, or in the
  implicit solve; transcribed
  under CVMix's Apache-2.0 grant, with the two v0.84-only options
  (`config_cvmix_kpp_EkmanOBL`, `config_cvmix_kpp_use_enhanced_diff =
  .false.`) refused by name. Three units the steps reach only whole also have
  their own oracle (`run_units.F90`): the short-wave fraction absorbed, the
  coupler's time averages (with the land-ice means) and the
  frequency-filtered thickness tendency. `woof hex ocean options` lists the v8.4.2
  inventory (248 options) and, with `--lane e3sm`, E3SM v3.2.0's (389), each
  with a status (G ported and gated, U ungated, P partial, M missing, E
  E3SM only; `--status` filters), and `data/source-diff-v842-e3sm.json`
  marks the routines the two trees share byte for byte. CVMix tidal mixing
  and double diffusion, which v8.4.2 only initialises, are refused by name in
  correct mode and stay the no-op in exact mode; the high-frequency thickness
  options and `config_dzdk_positive` are refused by name;
  `config_hmix_scaleWithMesh` runs in the forward mode's cold start.
  `woof hex ocean run --namelist namelist.ocean --streams streams.ocean
  --input init.nc --out DIR` runs the forward mode on an MPAS-Ocean init
  file as v8.4.2's `ocean_model` does: it reads the `mesh` and `input`
  streams (MPAS's local edge and vertex order and connectivity
  reindexing), derives the forward mode's mesh fields (deriv_two, the
  advection coefficients, the reconstruction), refuses a namelist option
  outside the port by name, and writes the output stream to `output.nc`
  and a bitwise `restart.npz` (`--restart` continues it). An init file
  v8.4.2's own init mode wrote, on a hexagonal channel and a
  variable-resolution mesh of five- to seven-sided cells, runs word for
  word with a native v8.4.2 `ocean_model` build at RKIND 4 and 8 (exact
  mode; RKIND 8 with `WOOF_GLIBC239_LIBM64=1`), every field it writes;
  GM's, KPP's and the slope tapering's diagnostic fields, which the
  port's pools do not carry, are not written yet. Three v8.4.2 quirks keep
  their words by default and have corrected opt-ins, each tested on its
  own: the ISOMIP freezing point taken at the boundary layer's salinity
  rather than its temperature
  (`woof_land_ice_isomip_freezing_salinity = 'boundary_layer_salinity'`),
  the Rayleigh bottom friction with its own coefficient and without the
  interior friction (`woof_rayleigh_bottom_friction = 'corrected'`), and
  no bottom drag on a dry edge instead of the refusal
  (`woof_bottom_drag_dry_edges = 'skip'`). The step
  checks its barotropic halo copies against the mesh once per mesh, not
  with two device reads per stage: on an 8,300-cell, 60-level torus a
  step takes 36 instead of 130 ms on an A6000 and 110 instead of 245 ms
  on an M3 Max, with the same words. Its level-independent loops
  (Coriolis, thickness flux, pressure gradient, del2/Leith, vertical
  momentum advection, stability, reconstruction and the split step's
  edge updates) run a thread per edge or cell and level, so a warp reads
  a column's consecutive levels: a 33,000-cell, 60-level step runs about
  1.9 times as fast on a (shared) A6000, the same words. Each barotropic
  subcycle's velocity kernels also add the thickness flux, the
  corrector's velocity copy and the running sum, so in the default
  configuration (predictor, two corrector iterations, no SSH2) a
  subcycle launches 4 kernels instead of 8, the same words: on
  an M3 Max the 8,300-cell step takes about 44 instead of 52 ms. On CUDA
  the barotropic stage is captured as a CUDA graph and replayed (the
  same kernels and arguments, so the same words; switch:
  `WOOF_OCEAN_CUDA_GRAPHS=0`): 9.9 instead of 10.7 ms on an A6000 at
  8,300 cells. On CUDA the barotropic transport and baroclinic update
  also run a warp per edge (the level sums still added in level order)
  and monotone vertical advection a thread per cell and level, so a
  column's loads coalesce: the 33,000-cell step takes 42 instead of 58 ms
  on an A6000, the same words. Metal keeps a thread per column,
  which is faster there (switch: `WOOF_OCEAN_COLUMN_LANES=1` or `32`).
  The run carries v8.4.2's globalStats analysis member
  (`config_AM_globalStats_enable`): the global sums, minima, maxima,
  averages, rms and column-sum extrema of 31 fields, the CFL number and
  the fresh-water conservation check, computed on startup and on its
  compute interval and written to its output stream and its
  `stats_*.txt` files, word for word with the native `ocean_model` at
  RKIND 4 and 8 (exact mode), each reduction a fixed-order loop on the
  GPU. Over no floating land ice its land-ice averages are 0 by default
  (`woof_global_stats_land_ice_area = 'zero'`; v8.4.2's NaN with
  `'v842'`). The surfaceAreaWeightedAverages and
  layerVolumeWeightedAverage members run too (the seven regions' masks,
  the area- and volume-weighted averages, minima and maxima of 30 surface
  and 26 layer fields, the active-tracer budgets' when on), word for word
  the same way; the volume maxima are the maximum of the layer maxima by
  default (`woof_layer_volume_max = 'max'`; v8.4.2's maximum of the layer
  minima with `'v842'`). mixedLayerDepths runs too (the temperature and
  density threshold and gradient depths, linear, quadratic or cubic), word
  for word; a column whose density gradient never reaches its threshold
  falls back to zTop at its largest gradient by default
  (`woof_mld_density_gradient_fallback = 'gradient'`; v8.4.2's deepest
  filled level with `'v842'`), and the quadratic interpolation passes
  through both bracketing points by default
  (`woof_mld_quadratic_endpoints = 'endpoints'`; v8.4.2's reversed
  endpoints with `'v842'`). timeSeriesStatsCustom runs too (avg, min, max,
  sum or sos of each real field of its stream, one buffer per reference
  time, its reference, duration, repeat and reset windows on MPAS's
  alarms), word for word; three v8.4.2 slips are corrected by default: a
  cold start's first window starts at its first sample
  (`woof_time_series_stats_first_window = 'reset'`; v8.4.2 accumulates
  onto the bootstrap copy of the field), a duration longer than its repeat
  is truncated to it (`woof_time_series_stats_duration_truncation =
  'duration'`; v8.4.2 sets the repeat to the reset interval), and a
  window's first sample sets `xtime_end`
  (`woof_time_series_stats_reset_xtime_end = 'end'`). Its restart stream,
  months or years in its intervals, a var_struct in its stream and the
  Daily, Monthly and Climatology instances are refused. The other analysis
  members are refused by name.
  `normalVelocitySurfaceLayer` is the top level's `normalVelocity` on
  every edge by default (`woof_surface_velocity_edges = 'all'`; a
  default output change: v8.4.2 copies only the first nCells local edges
  (`nEdgesArray(2)` when APVM is on, which on an unnested block can be
  every edge) and leaves the rest holding earlier words, kept with `'v842'` and in
  exact mode). At RKIND 8 the run is MPAS's double build, which promotes
  the default real: the `-1e34` the vertical mixing writes below a
  column's bottom is binary64 (a default output change at RKIND 8 on land
  levels only; the E3SM lane keeps the binary32 word widened, since coupled
  E3SM's build does not promote). `indexSurfaceLayerDepth`'s `-9.e30` (KPP's
  surface layer deeper than the column) follows the same rule: a default
  output change at RKIND 8 of 1.7e-9 relative in that fill. The output
  carries the field when it holds the `diagnostics` struct, as the built-in
  output does without a streams file.
  The compass standard cases (baroclinic channel 10 km, lock exchange
  0.5 km, overflow 10 km, internal waves 5 km, sea mount 6.7 km), built
  and initialised by v8.4.2's own init mode at their compass resolutions
  and run with their compass forward namelists, are word for word with the
  native `ocean_model` at RKIND 8 (exact mode) at 10 steps on every
  backend and at 100 steps on CUDA, and their long runs (lock exchange
  18 h, baroclinic channel 15 days, sea mount 30 days) to the last word
  of the last record. Their physics: the lock exchange's bottom front
  runs at 0.92 of the hydrostatic 1/2 sqrt(g'H) (v8.4.2's own speed, the
  same 0.92-0.94 at 0.1-10 m^2/s and a 30 s step), its normalized RPE
  change of the order Petersen et al. (2015) report; the channel's mean
  rate of RPE change over 15 days is about 3.0e-3 W m^-2 (Ilicak et al.
  2012 and Petersen et al. 2015 report 2e-4 to 8e-4 over 320 days at
  10 km); the sea mount's spurious velocity after 30 days is v8.4.2's own
  0.41 m/s (10 sigma levels over a 4500 m mount; the plan's 1 cm/s holds
  for z-levels, not for this sigma case)
  (`tests/test_mpas_ocean_standard_cases.py`). The run door also reads the
  `forcing_data` stream (`input_interval="initial_only"`; a time-varying
  interval is refused): its members from their file after the input
  stream, as the forward mode reads its remaining input streams, with the
  active tracers' surface and interior restoring
  (`config_use_activeTracers_surface_restoring`, `_interior_restoring`)
  now admitted. With it the compass wind-driven cases run word for word
  too: soma (32 km on the sphere, compass's SOMA_32km_grid mesh, 8,521
  cells, 100 levels, a double-gyre bulk wind stress, KPP, Richardson
  mixing, del4, JM EOS) and ziso (20 km doubly periodic 1000 x 2000 km,
  5,600 cells, 100 levels over a sloping shelf, a zonal wind, KPP,
  surface and interior restoring), at 10 steps on every backend, 100 on
  CUDA, and their long runs (soma 10 days, ziso 12 hours) to the last
  record. The plan sets no physics target for these two; started from
  rest, the wind does positive work on the surface flow (a mean 7.4 GW over
  soma's 10 days, 6.6 GW over ziso's 12 hours)
  and the surface kinetic energy grows, both at v8.4.2's own values. Their
  records are held as SHA-256 digests of their words, field by field and
  level by level (68 and 19 MB of records do not compress). At RKIND 8 the
  diagnostics' missing-neighbour sentinels (`-1e34` at index nEdges+1 and
  nCells+1) are binary64 under the same run-door switch as the vertical
  mixing's land levels; no output field carries them. ISOMIP+ Ocean0
  (5 km, compass's legacy `isomip_plus/5km/Ocean0`: the geometry
  processed, two init steps with the cull, ten land-ice-pressure
  adjustment runs, the forward run with Jenkins melt, top drag, KPP, the
  JM EOS, interior restoring and the surface bulk forcing, now admitted
  by the run door as `config_use_activeTracers_surface_bulk_forcing`) is
  word for word with the native `ocean_model` at RKIND 8: the isomip_plus
  init mode on the real geometry and the culled 1,148-cell mesh (every
  cell field of the init and forcing files), each one-hour adjustment run,
  and the forward run at 10 steps on every backend and at 100 on CUDA.
  v8.4.2's adjustment converges (the largest sea-surface change under the
  ice falls from 17 cm to 0.02 mm over ten iterations) and after 100 steps
  its mean melt rate under the ice is 7.44 m/yr, the port's the same.
  The input geometry (Cornford and Asay-Davis 2016, GFZ Data Services,
  doi:10.5880/PIK.2016.002) is CC BY-SA 4.0: nothing derived from it is
  in the repository or the wheels. The test downloads it and compass's
  5 km base mesh into `~/.cache/woof/isomip_plus` (or
  `WOOF_ISOMIP_PLUS_CACHE`) and runs the native pipeline there
  (`tools/mpas_ocean_native/make_isomip_ocean0.py`) where a native build
  is (`WOOF_MPAS_OCEAN_NATIVE`); otherwise it skips
  (`tests/test_mpas_ocean_isomip_ocean0.py`);
- MPAS-Ocean oracle fixtures, test-only (no model change): a split-explicit
  step with edges that have no levels (both cells outside the mesh) and
  `mpas_initialize_deriv_two` on spherical meshes, both generated by v8.4.2's
  own routines (`tools/mpas_ocean_oracle`, `--piece split_step_dry` and
  `--piece deriv_two`; the RKIND 8 oracles are built with MPAS's own
  default-real promotion). Hex matches both word for word (RKIND 8 on a sphere needs
  `WOOF_GLIBC239_LIBM64=1`).
- MPAS-Ocean mesh geography for straits and variable resolution
  (`woof.hex.mpas_ocean.geography`, plan S1; woof-original, no upstream
  oracle, no model numerics touched). Density builders for `woof mesh
  --density-raster` through the hex density pipeline and its one gradient
  limiter: the coast (refined offshore of the bathymetry's own shoreline),
  the bathymetry slope (spacing from the topographic length H/|grad H|),
  the Rossby radius (MPAS-Tools' RRS latitude law, or Hallberg 2013's
  radius from depth with a constant N) and straits (a table of axes, widths
  and sill depths; three cells across, one only for a declared critical
  passage); `woof hex ocean density`. The cull: a flood fill from a seed
  that keeps declared basins, with the critical passages forced open and
  the land blockages forced closed (49 transects from MPAS-Dev
  geometric_features, BSD, in `data/critical_transects.v1.json` with its
  notice), widened poleward of 43 degrees as compass does, and a cull-mask
  hash for the mesh manifest. Passage cells take the sill depth (the
  deepest bathymetry along the transect in the cell), not the cell mean;
  rx0 smoothing raises the deep side of a steep edge so sills keep their
  depth, and never deepens a passage cell (two passages too close for rx0
  between them are reported, not forced). Ocean mesh-quality gates (`woof hex ocean quality`) and a CFL
  report with suggested `config_dt`/`config_btr_dt` and a split-implicit
  recommendation (`woof hex ocean cfl`). The global init takes the
  resulting depths (`bottom_depth_observed`; default unchanged). Gate: on
  QU240 with ETOPO 2022 the Mediterranean stays joined, passages sit at
  their sills, rx0 <= 0.2, and an unstratified lake at rest stays at rest
  for 24 steps (`tests/test_mpas_ocean_geography.py`);
- MPAS-Ocean strait tests, idealised (plan S3a, woof-original, test-only;
  nothing default changes). `woof.verify.mpas_ocean_planar.planar_hex`
  builds MPAS-Tools' doubly periodic planar hexagonal mesh (checked against
  the compass lock exchange's mesh: the same cells, stencils and TRiSK
  weights). `woof.verify.mpas_ocean_straits` joins two 48 km basins by a
  channel 1 to 20 cells wide and releases the lock exchange's cold and warm
  water at the channel's middle, with the basins as deep as the channel (a
  contraction) or three times deeper (a sill), biharmonic momentum
  viscosity 3e6 m^4/s and convective mixing. The exchange is compared with
  two-layer hydraulics' 1/4 W sqrt(g' H^3). On the three-cell contraction
  woof in exact mode and MPAS-Model v8.4.2's own `ocean_model` write the
  same words for the whole 24 h run (every common output record of
  velocity, thickness, temperature and ssh; also with biharmonic
  viscosity), so the shortfall from the theory is v8.4.2's: MPAS-Ocean has
  no free-slip walls (a boundary vertex's vorticity counts the land edges'
  zero velocity), which costs about half a row of the channel's width, and
  the same model with no contraction moves 0.85-0.90 of the theory, as
  v8.4.2's compass lock exchange front runs at 0.92. Measured on Metal
  (contraction): 0.60, 0.76, 0.84, 0.88 and 0.89 of the theory 1, 3, 6, 10
  and 20 cells wide; sill 0.61, 0.72 and 0.76 three, six and ten cells
  wide (not steady; its inviscid value lies between Farmer and Armi's
  0.208 and 0.25). The gate on CUDA:
  at least 0.85 ten and twenty cells wide, the exchange growing with the
  width, the fitted wall loss at most one row, and the sill (report-only)
  at least 0.5; Metal runs the contraction 3 and 10 cells wide
  (`tests/test_mpas_ocean_straits.py`). The global var-res strait run
  (S3b) is not done;
- MPAS-Ocean scale-aware settings per mesh (plan S2a, opt-in; nothing
  default changes): `woof hex ocean preset NAME` prints E3SM v3.2.0's own
  per-mesh row (28 meshes, from `namelist_defaults_mpaso.xml` at the
  pinned commit: time steps, del2/del4, mesh scaling, GM/Redi closures and
  tapers, land-ice fluxes) as a v8.4.2 namelist (`--lane v842`, options
  v8.4.2 lacks are dropped and named) or as E3SM-lane options
  (`--lane e3sm`); `--fit MESH` gives WOOF's settings for any mesh: mesh
  scaling on, del4 at the finest cells 1.5e10 (dx_min/10 km)^3 m^4/s
  (E3SM's RRS and QU rows lie on it to 4 %; the EC rows sit lower) and
  the CFL report's steps. The E3SM lane's mesh-density form (`config_hmix_scaleWithMesh`
  without `config_hmix_use_ref_cell_width`, which most of the E3SM rows
  and `--fit` set) is ported by S2b, below;
- MPAS-Ocean mesh-density mixing scaling in the E3SM lane (plan S2b,
  opt-in; nothing default changes): `ocn_meshScaling`'s mesh-density form,
  `1/(mean density/max)^(1/4)` for del2 and `^(3/4)` for del4, with
  `config_maxMeshDensity` given or taken from the mesh, on the device
  (glibc's `pow`). It is word-exact against E3SM v3.2.0's `ocn_meshCreate`
  on two new oracle mesh cases (`tests/test_e3sm_ocean_oracle.py`).
  A two-resolution transition gate (`woof.verify.mpas_ocean_transition`,
  slow): a zonal flow through a 240-60 km cap with the `--fit` settings
  keeps the band's 2-dx KE-change noise within the hex screen's factor 2
  of the cap and far field, and below the unscaled run's. The band is
  still about 7x noisier than a uniform 240 km mesh. That is TRiSK's
  truncation on graded cells, which viscosity does not damp, so it is
  reported, not gated;
- MPAS-Ocean moving high-resolution region, the remap (plan M1a,
  woof-original, opt-in; nothing default changes): an ocean member's
  columns (`bottomDepth`, `maxLevelCell`, resting partial bottom cells)
  follow from one geometry master, so moving A -> B -> A gives A's columns
  bit for bit; cells identical in both members are copied bit for bit; the
  band is remapped level by level in the z* frame over the first-order
  spherical overlap (monotone, a uniform level stays uniform, new wet
  levels filled from above), the band's resting-volume change goes into one
  ssh offset (refused beyond 1 mm by default) and a monotone fixer makes
  each tracer's content exact. Cell velocity vectors from the edges ride
  the remap as momentum; edges take their cells' mean along the normal and
  one barotropic potential solve sets the transport divergence. Fixed-order
  device kernels, correctly rounded host sums. Gates: G-M1 (volume, heat,
  salt, passive content to 1e-14, monotone) and the static G-M2 (20 random
  moves keep a lake and a stratified ocean at rest)
  (`tests/test_mpas_ocean_moving.py`);
- MPAS-Ocean moving high-resolution region, the model run (plan M1b,
  woof-original, opt-in; nothing default changes): `move_pools` carries a
  running MPAS-Ocean v8.4.2 member's pools onto the next member's init
  pools. Edges between two copied cells are copied bit for bit. The
  barotropic correction is confined to the cells that are not copies, with
  a zero potential on the copies. The tracer fixer first bounds each cell
  by its own donors' range at the level, and falls back to the band's range
  only where that cannot restore the content. `reconcile='ocean'` spreads
  the volume a band's new bathymetry holds differently over the whole
  ocean, stretching the copied columns as z* does, so no ssh step forms at
  the band's edge. Every receipt carries the band's offset and the global
  mean's shift; `ssh_drift_check` totals the shift (it is bounded by how
  much the members' geometry disagrees and does not grow with the number
  of moves) and warns beyond 1 cm. `woof.verify.mpas_ocean_moving` runs
  the ocean on a family of stitched members and uses `'ocean'` by default:
  with relief, partial bottom cells and cell-mean sampling leave band
  offsets of 2 to 66 cm per move, which would make waves. Gates
  (`tests/test_mpas_ocean_moving_run.py`, slow):
  - G-M2 absolute, 20 moves 3 h apart: a lake over relief and a
    stratified ocean over a flat bottom keep max |u| below 1e-8 m/s and
    the ssh rms about its mean below 1e-6 m.
  - G-M2 relative for a stratified ocean over relief: max |u| and kinetic
    energy are no more than 10% above a no-move control's, and grow no
    faster. v8.4.2's pressure-gradient error alone reaches 0.04 m/s in
    63 h there, so the plan's absolute criterion cannot be met. This
    deviation from the plan was agreed 2026-12-18.
  - G-M3, on a 240/60 km family: after each move of a warm-core eddy, the
    fast ssh variance and barotropic KE are < 1% of the eddy's and < 2x
    the control's. "Fast" means the 6 h after the move minus a quadratic
    in time, measured on the moved state's own samples. The move also
    keeps at least 95% of the eddy's resolved KE, the KE of
    edge(cell vectors(u)). On hexagons the edges carry a grid-scale mode
    that cell vectors cannot hold (17-35% of an adjusting eddy's KE here),
    and no move can carry it, so the gate measures the resolved part
    (agreed 2026-12-18).
- MPAS-Ocean moving high-resolution region, exact-overlap bathymetry (plan
  M1c, woof-original, opt-in for moving members only):
  - `ReferenceDepths` is a fixed fine tiling with a depth per tile, and
    `moving_master` builds the moving region's geometry master from it.
  - Each member cell's depth is the overlap-weighted mean of the tiles it
    covers, using exact spherical overlaps. So area x depth summed over any
    set of cells is the reference's volume over their union, whatever the
    mesh.
  - Moving members use `min_pbc_fraction` 0 (user decision 2026-12-18).
    v8.4.2's 0.1 moves a thin bottom cell's floor by up to a tenth of its
    layer, and no two tilings do that alike. Every other init keeps 0.1.
  - Result on a relief walk: the band offset per move goes from 2-66 cm
    (raster means, 0.1) to exactly 0. Exact overlap with 0.1 alone still
    leaves 0.5-20 cm. The global mean ssh no longer shifts.
  - Every move receipt names the master's `min_pbc_fraction` and where its
    cell depths came from.
- MPAS-Ocean moving high-resolution region, the psi/chi velocity remap
  (plan M2, woof-original; the moving region's default, approved by the
  user 2026-12-18 for moving members only; nothing else changes):
  - `move_pools(..., velocity_remap='psichi')` also carries each level's
    relative vorticity at the vertices and divergence at the cells. The
    vorticity goes over the exact overlap of the two members' vertex
    triangles (`dual_map`, batched spherical clipping) and the divergence
    over the cell map, each as an intensive mean over the donors wet at
    the level.
  - The edges from the cell remap are then corrected by the smallest
    change, weighted by each edge's KE weight `dvEdge dcEdge`, that meets
    both. That change is a streamfunction's curl plus a potential's
    gradient, so the first guess keeps its harmonic part. Copied edges stay
    bit for bit, and the barotropic transport correction runs afterwards as
    before. There is one sparse direct solve per wet pattern, on the host,
    deterministic.
  - This carries the hexagonal C-grid's grid-scale mode, which the cell
    vectors cannot hold. `velocity_remap='cell'` keeps the M1a projection.
  - Volume, heat, salt and tracers are unchanged (G-M1), and a state at
    rest stays exactly at rest.
  - G-M3 (240/60 km, three moves, pb CUDA): a move keeps 0.870-0.969 of
    the eddy's whole KE, against 0.798-0.941 with the cell remap. Measured
    as before, against the resolved KE before the move, it keeps 1.02-1.11
    (was 0.963-0.973). The fast ssh variance and barotropic KE after a move
    stay below the no-move control's. The new gate for psi/chi is >= 0.85
    of the whole KE per move, on top of the existing >= 0.95 resolved.
    Both remaps also have an upper bound: no move may raise the whole KE
    (ratio <= 1). The resolved ratio above 1 is the grid-scale mode that
    psi/chi carries, not new energy: the whole KE always falls at a move,
    and grid-scale noise shrinks (max |u| x0.64 per move on the stitched family).
  - G-M2 still passes. A lake over relief stays at max |u| 2.6e-11 m/s,
    and a stratified flat ocean at 3.7e-12. A stratified ocean over relief
    reaches at most 0.61x the no-move control's max |u| and 0.52x its KE.
  - Gates: `tests/test_mpas_ocean_moving.py` (the vorticity/divergence
    solve is the identity on one mesh, grid-scale noise does not grow, a
    curl carries no divergence on graded meshes, dry levels' fill values
    are ignored) and `tests/test_mpas_ocean_moving_run.py` (G-M3 run with
    both remaps).
- MPAS-Ocean moving high-resolution region, carried by the controller
  (plan M2, woof-original, opt-in; nothing default changes):
  - `woof hex moving run` couples MPAS-Ocean when the case has an
    `mpas_ocean` block. Preparation builds each member's own ocean init
    (`global_init_v842 --moving-reference GRID`: exact-overlap depths of
    the reference, `min_pbc_fraction` 0; the reference's tile depths are
    cached beside the members), and each segment gets
    `--ocean-mode mpas-ocean --mpas-ocean-init` for its member.
  - At a move the moving route hands the coupled ocean the move's overlap
    map. `woof.hex.coupled.ocean_moving` restricts it to the two members'
    ocean cells and carries the state with `move_pools` and
    `reconcile='ocean'` (user decision 2026-12-18). The clock, window
    count, books and E3SM budget tables carry on. The atmosphere's window
    sums are remapped conservatively (both members cover the whole sphere),
    so a move inside a window loses no flux. The river runoff is not
    carried: after a move it restarts from the new member's own state. The receipt lists every move with the cumulative global ssh
    shift, and a warning is logged beyond 1 cm. The coupled sea ice is
    refused on a moving run for now.
  - The ocean-only driver (`woof.verify.mpas_ocean_moving.MovingOcean`)
    can checkpoint and resume. A resumed run, before or after a move, ends
    on the straight run's words.
  - G-M4 (`tests/test_mpas_ocean_moving_m2.py`, slow): a warm-core eddy
    (600 km, about 20 fine cells across) drifting west for 60 days, with a
    60 km cap of 1600 km in a 240 km mesh moved after it. The run is
    compared with a uniform 60 km reference and with the same first member
    never moved (the control). The gates:
    - the eddy centre stays within half a fine cell (30 km) of the
      reference's;
    - the surface APE stays within 10% of the reference's;
    - the KE, averaged over an inertial period, stays no more than 10%
      below the control's (one-sided; user decisions 2026-12-18 and
      2026-12-20).
    The run is 60 days on CUDA and 10 days elsewhere. The eddy first
    leaves its member's centre after about 16 days, so the 10-day run
    tests only the no-move path.
  - The eddy gates G-M3 and G-M4 run with a Laplacian momentum viscosity
    of 5000 m^2/s (`EDDY_GATE_HMIX`; user decision 2026-12-20). The
    v8.4.2 defaults have no horizontal momentum dissipation. Undamped, the
    hexagonal C-grid's spurious vorticity mode (the part of the edge
    velocities that no cell vector holds) grows to about 28% of the eddy's
    KE in 16 days. That mode belongs to one mesh, so no remap can carry it
    to another: each move lost 15-20% of the KE, although every stage of
    a move is lossless between identical members (new regression test).
    Damped, the mode holds about 1% and a move keeps 99%. On pb CUDA (60
    days, 3 moves), G-M4 then keeps at least 0.982 of the control's KE.
    The centre stays within 11.4 km of the reference's and the APE within
    0.6%. Damped, a G-M3 move keeps 0.918-0.977 of the whole KE with
    psi/chi, against 0.848-0.943 with the cell remap.
  - Mesh quality of the moving family (`woof.verify.mpas_ocean_moving`).
    The version-1 cap template had near-cocircular quads (dvEdge/dcEdge
    down to 0.044). The del4 tendency's curl term divides by dvEdge, so the 60 km
    preset del4 (3.24e12 m^4/s, scaleWithMesh, 30 min) blew up on day 2.
    The template is now built with `--geometry 2 --field steps`: geometry
    2's finishing relaxation on version 1's stepped field, so the spacing
    profile and the cell count are kept (12,570 against 12,574 cells).
    The new analyser `del4_stiffness` gives dt nu4 lambda_max of the
    preset del4 (the kernel's two passes): 1.18 on the version-1 family,
    which blew up on day 2, and 0.34 on the new one, on every member
    tried. A test keeps every member below 0.5.
    The preset now runs 16 days across a move without growth. A stale
    version-1 template in a kept directory is refused. The eddy gates
    keep del2 (`EDDY_GATE_HMIX`, the user decision). No default numerics
    change: only the verify module's meshes do.
- MPAS-Seaice: variational EVP internal stress with its basis set-up
  (Wachspress and PWL under every integration rule, computed on the host
  in the init; the RKIND 8 metric terms need `metric_libm` because
  glibc's binary64 asin and tan are not correctly rounded), the
  weak-form stress divergence (`config_stress_divergence_scheme =
  'weak'`, its normal vectors computed on the host in the init; on a
  sphere it needs `metric_libm` too), the velocity
  solve and elastic subcycles, the pre-subcycle routines, ocean stress,
  incremental-remap advection on planar and spherical meshes (the rotated
  grid, hexagons and quadrilaterals, variable resolution) with its
  optional conservation and monotonicity checks (one rank), a forward
  time step with advection (N steps, bitwise restart), and the column
  package's (colpkg's) initialisation and aggregation (RKIND 8: the
  tracer object, thickness categories, salinity profiles, initial ice
  state, coupler fields, aggregate and state update), and its BL99
  vertical thermodynamics (`ice_atmo`'s stability-corrected boundary
  layer, the temperature solve, growth and melt, snow ice). Its
  boundary layer calls atan, and the shortwaves call sin, cos, atan and
  asin: correct mode takes the correctly rounded functions (MIT, in every
  build), exact mode needs glibc's words and so the LGPL libm opt-in
  `WOOF_GLIBC239_LIBM64=1`, without which it is refused by name
  (`woof_quirk_corrections = 'all'` or `'none'` decides over the mode).
  Also its ITD thermodynamics (BL99 or mushy: the linear remap of the
  thickness distribution or the delta function, frazil and new ice,
  lateral melt, rebinning and zapping, with level, CESM or topo ponds),
  and its ridging (both participation and both redistribution functions,
  the ridging iterations and the cleanup after them), neither of which
  needs an opt-in, and its shortwave: the delta-Eddington shortwave (the
  Registry default: the orbit, the solar zenith angle and `run_dEdd` with
  level, CESM, topo or no ponds, on BL99, mushy or zero-layer ice), the
  CCSM3 shortwave with constant or computed albedos, the coupled
  shortwave, `column_prep_radiation` and the initial shortwave. Also the
  coupling preparation
  (`seaice_column_coupling_prep` and `seaice_column_scale_fluxes`: cell
  albedos, pond freshwater feedback, shortwave scaling, fluxes per unit
  ice area; RKIND 4 and 8, no opt-in), with the stand-alone ocean mixed
  layer it runs first by default (`ocean_mixed_layer_v842`: the open
  ocean's boundary layer and `colpkg_ocn_mixed_layer`'s SST and
  freezing/melting potential; RKIND 8, its atan as the thermodynamics'
  above). Four v8.4.2 column bugs keep their words by default and have
  named opt-in corrections (`woof_v842_corrections`): the swapped coupled
  surface and conductive fluxes, the ice velocity in the boundary layer
  (a vertex's u and no v), CCSM3's absorbed shortwave over `ncat`
  layers, and the delta-Eddington's infinite extinction in ice without
  volume. The column package's part of the time step chains these over
  several steps, word for word with v8.4.2: the diagnostics' and fluxes'
  re-initialisations, the pre-dynamics (shortwave preparation, vertical
  and ITD thermodynamics), the column dynamics (ridging), the
  post-dynamics (shortwave and coupling preparation) and the stop on an
  abort, with the day and time read from the step's clock
  (`column_step_v842`). The forward time step runs it with the velocity
  solver, as v8.4.2's `seaice_timestep` does under
  `config_use_column_package` (`timestep_v842`, RKIND 8): the solver's
  ice strength is the column package's `colpkg_ice_strength` (Rothrock75's
  ridging energy or Hibler79's), the fluxes are finalised after each step
  (or left for a coupler after the last), and an abort raises
  `ColumnAbort` with its step, cell and message, word for word with
  v8.4.2 on CUDA and Metal. The elastic subcycles check
  their arrays once per solve and work out their compile options once per numerics mode:
  120 subcycles on a 9,200-cell torus take about 34 instead of 39-41 ms a step on
  an M3 Max, with the same words. Each subcycle computes the ocean
  stress coefficient and solves the velocity in one launch (a vertex's
  solve reads only its own coefficient), so the step launches 120 fewer
  kernels: about 30 instead of 33 ms on an M3 Max, the same words.
  The column biogeochemistry's framework and brine height
  (`config_use_column_biogeochemistry` with `config_use_brine`, opt-in;
  `column_bgc_v842`): the brine fraction tracer, the init's grids,
  profiles and ocean concentrations, and `column_biogeochemistry`'s
  flushing, flooding and Darcy velocity, RKIND 8 with no opt-in, word for
  word with v8.4.2 on CUDA and Metal. v8.4.2's diatom carbon to nitrogen
  ratio (the proteins') has a named correction (`zbgc_c2n_proteins`).
  The brine fraction is carried through the ITD (new ice, the thickness
  surplus, zapped categories), ridging, the remap, the column step and
  the coupled step (the ocean biogeochemistry fluxes zeroed and scaled),
  word for word on CUDA and Metal. v8.4.2's step writes the algae's
  `totalChlorophyll` through a null pointer when the brine height runs
  alone (it dies on every step), so the step refuses that configuration
  unless the correction `bgc_inactive_diagnostics` is named. The vertical
  salinity (`config_use_vertical_zsalinity`, BL99) is inert in v8.4.2,
  which never sets the column package's `solve_zsal` and copies
  `verticalSalinity` only with the vertical tracers; every column stage
  (the init, the brine height's step, the vertical and ITD
  thermodynamics, the ridging, the column step and the coupled step)
  keeps that word for word, and the correction `zsal_solve` solves it
  (`compute_microS`, `solve_S_dt`, the salt fluxes, BL99's `dTemp`, and
  in the ITD and the ridging the new ice's salt loss, `adjust_tracer_profile`,
  `lateral_melt_bgc` and `zap_small_areas`' salt) in every one of those
  stages, word for word on CUDA and Metal with an oracle built from
  `zsal_solve.patch`. The vertical tracers (`config_use_vertical_tracers`)
  with the nonreactive tracer (`config_use_nonreactive`) run in the init,
  `column_biogeochemistry` (`update_snow_bgc`'s scavenging,
  `z_biogeochemistry`'s mobile and stationary phases and
  `merge_bgc_fluxes`), the ITD thermodynamics and the ridging
  (`add_new_ice_bgc`, `lateral_melt_bgc` and `zap_small_areas`' tracer
  into `oceanBioFluxes`) and the column step (the snow and ice layers
  separated after the pre-dynamics and combined before each ridging, the
  vertical thermodynamics, the shortwave and `coupling_prep`) and the
  coupled step with the velocity solver, with or without the incremental
  remap between the dynamics subcycles (it moves the separated snow and
  ice layers), word for word with v8.4.2 on CUDA and Metal. Three v8.4.2 quirks there have opt-in
  corrections: `zap_snow_area` (`zap_small_areas` hands `zap_snow` the area
  it has just zeroed, so the snow surface layer's tracer drops out of the
  flux; the correction passes the category's area),
  `subcycle_snow_ice_tracers` (v8.4.2 combines every dynamics
  subcycle but separates once a step, so an earlier subcycle's ridging of
  the tracers is lost) and `bgc_snow_new_category` (without the vertical
  thermodynamics `update_snow_bgc` divides 0/0 for a category the last
  step opened, and `oceanBioFluxes` is NaN; on Metal that NaN's sign bit
  is the opposite of x86's, the one word not compared bitwise there). The
  z-aerosols
  (`config_use_zaerosols`: two black carbons and a dust, alone or with the
  nonreactive tracer) run through the same stages and steps, with the
  dust's ocean flux in `oceanDustIronFlux`, word for word with v8.4.2;
  the opt-in correction `zaero_snow_scavenging` gives each its own snow
  scavenging, where v8.4.2 indexes the table by list position and gives
  all three 0.03. With `config_use_shortwave_bioabsorption` (bulk or
  `config_use_modal_aerosols` optics) the delta-Eddington shortwave
  carries the z-aerosols' optics and `bioTracerShortwave`, word for word;
  the opt-in correction `shortwave_bio_grid` remaps onto the biology grid,
  where v8.4.2 passes the ice's vertical grid. The vertical biochemistry
  (`config_use_vertical_biochemistry`: three algae, with nitrate and
  optionally ammonium and silicate) runs in the init,
  the ITD thermodynamics, the ridging and
  `column_biogeochemistry` (`algal_dyn`'s growth, uptake, grazing,
  mortality and nitrification, and the uptake, production and
  chlorophyll sums), word for word with v8.4.2; the opt-in correction
  `total_chlorophyll` counts each category's chlorophyll once, where
  v8.4.2 adds the cell's running total once per category;
  `algae_without_nitrate` runs the algae without the nitrate tracer,
  which v8.4.2 stops on; `shortwave_category_stop` keeps one category's
  shortwave remap stop from zeroing the later categories' z-aerosol
  shortwave tracers. The other
  stages refuse it until its later phases land. The other biogeochemistry flags are
  refused by name until their phases land;
- MALI: the shallow-ice velocity solver, masks and geometry diagnostics,
  thermal initialisation, the thermal solver and basal melt, thickness
  and tracer advection, calving (every option, and front restoration,
  whose restored columns are gathered and re-initialised on the device),
  subglacial hydrology (each subcycle takes its adaptive step from one
  device read; the edge minima are a parallel reduction with the serial
  fold's words), one forward-Euler time step, and the forward mode
  around it (the clock with its adaptive-step force alarm, the cold-start
  initialisation, the initial solve and the time-step loop, with a
  bitwise restart; `woof/hex/mpas_ice/forward_v842.py`), word-exact over
  the dome, EISMINT2 A, hydrology and enthalpy-benchmark cases on uniform
  and variable resolution meshes; `woof hex ice run --namelist
  namelist.landice --input landice_grid.nc --out DIR` runs it from an
  MPAS land-ice input file to the oracle's words (`output.nc`, and a
  `restart.npz` to continue from); MALI's side of the land-ice/ocean seam
  exports `landIcePressure`, `landIceFraction`, `landIceMask` and the
  liquid (grounding-line discharge) and solid (calving) runoff, and
  imports the ocean's floating basal mass balance
  (`woof/hex/mpas_ice/ocean_seam_v842.py`, graded by conservation); the
  land-ice core's registry status is now `ported_subset` (velocity
  solvers 'sia', 'simple' and 'none'), and its global statistics
  (`config_stats_interval`, `woof/hex/mpas_ice/statistics_v842.py`) match
  v8.4.2's log report character for character, with
  `woof_statistics_extrema = 'ice'` as an opt-in correction, and so do
  its analysis members `globalStats` and `regionalStats`
  (`woof/hex/mpas_ice/analysis_v842.py`: every word and every compute's
  time against v8.4.2's driver and members compiled verbatim, their
  alarms on the streams' reference times; the door writes each stream's
  records), with `woof_analysis_empty = 'corrected'` (0 for a mean over no
  ice, which v8.4.2 leaves NaN) as an opt-in correction. Two v8.4.2 quirks have opt-in corrections, off by
  default: `woof_sgh_init_mask = 'corrected'` and
  `woof_enthalpy_advection_units = 'corrected'` (the advection converts
  enthalpy in Celsius, as the thermal solver does, so the EISMINT2
  enthalpy ice no longer melts away);
- the coupler's ocean import merge, E3SM v3.2.0's `prep_ocn_merge`
  (`woof/hex/coupled/prep_ocn_merge_e3sm.py`, opt-in, not called by the
  coupled step): x2o built from the atmosphere, sea ice, runoff, waves,
  land ice and the atmosphere/ocean fluxes, weighted by the ice and
  open-ocean fractions, with E3SM's own field matching and aborts.
  real(r8), word-exact on CUDA and Metal against the routine compiled
  verbatim on the pinned MCT (`tools/e3sm_coupler_oracle`); the water
  isotopes are refused by name;
- the coupler's sea-ice import merge, E3SM v3.2.0's `prep_ice_merge`
  (`woof/hex/coupled/prep_ice_merge_e3sm.py`, opt-in): x2i from the
  ocean, atmosphere, land ice and waves by shared name, with rain, snow and
  the ice runoff summed and scaled by `flux_epbalfact`. real(r8),
  word-exact on CUDA and Metal against the routine compiled verbatim on
  MCT; the water isotopes are refused by name;
- MPAS-Ocean's coupler import and export, E3SM v3.2.0's `ocn_import_mct`
  and `ocn_export_mct` with `mpaso_cpl_indices_set`
  (`woof/hex/coupled/ocn_coupling_e3sm.py`, opt-in): x2o into the forcing
  arrays (the removed Antarctic runoff, the precipitation factor, the
  sea-ice pressure cap, the waves coupled two ways, the 10 m wind) and o2x
  from the surface state, the frazil, the land ice and the 3-D thermal
  forcing. real(r8), word-exact on CUDA and Metal against the routines
  compiled verbatim; the BGC, DMS, MacroMolecules and CFC tracers are
  refused by name, and so is what E3SM writes or reads out of bounds.
- MPAS-Seaice's coupler import and export, E3SM v3.2.0's `ice_import_mct`
  and `ice_export_mct` with `mpassi_cpl_indices_set`
  (`woof/hex/coupled/ice_coupling_e3sm.py`, opt-in): x2i into the ocean,
  atmosphere, aerosol, z-aerosol and wave arrays (Icepack's sea freezing
  temperature, the frazil mass) and i2x from the fraction, the basal
  pressure, the stresses rotated back to the geographic grid and the
  fluxes. real(r8), word-exact on CUDA and Metal against the routines
  compiled verbatim with the pinned Icepack; the rotation's libm words are
  an input. The coupled column biogeochemistry is refused by name, and so
  is what E3SM reads out of bounds or through an unset pointer.
- The coupler's surface fractions update, E3SM v3.2.0's `seq_frac_set`
  (`woof/hex/coupled/seq_frac_e3sm.py`, opt-in): the ice grid's `ifrac`
  and `ofrac` from `Si_ifrac` and the domain fraction, mapped to the ocean
  and atmosphere grids (copy, rearrangement or MCT's sparse matrix
  multiply in its own element order), with `seq_frac_check`'s stops.
  real(r8), word-exact on CUDA and Metal against the routines compiled
  verbatim on MCT.
- The coupler's atmosphere-ocean flux, E3SM v3.2.0's
  `seq_flux_atmocn_mct` over `shr_flux_atmOcn`
  (`woof/hex/coupled/flux_atmocn_e3sm.py`, opt-in): `seq_flux_init_mct`'s
  mask and the E3SMv1 scheme (the default) into `xao`, with the implicit
  stress, gustiness, the cold-air outbreak scaling, the convergence
  switches and dead models, and E3SM's and MCT's stops. Also COARE v3.0
  (scheme 1, implicit stress), UA (scheme 2, explicit stress) and the
  diurnal cycle (`flux_diurnal`, over scheme 0 or COARE, its warm-layer
  state in xao). real(r8), word-exact on CUDA and Metal against the
  routines compiled verbatim on MCT. It calls glibc's atan: exact mode
  (`FluxOptions.physics_mode='exact'`) needs `WOOF_GLIBC239_LIBM64=1` and
  is refused by name without it; correct mode (the default) takes the
  correctly rounded atan (`cr_trig64_g239.cuh`, within 1 ulp of glibc's;
  0 differing words on 25 of the 26 fixture cases, 6 words by at most 4 ulp
  in the diurnal COARE cold start).
  In exact mode the E3SMv1 scheme's MAX and MIN give the operand the
  gfortran-compiled routine gives on a NaN; in correct mode three calls
  keep their earlier order. The two differ only where one of those calls
  meets a NaN.
  Refused by name: the combinations where E3SM's own result is undefined
  (COARE with the explicit stress reads an absent array; UA and the
  diurnal scheme 0 with the implicit stress read an unset `vscl`), the
  two-way wave drag and the water isotopes.
- The coupler's ocean albedos, E3SM v3.2.0's `seq_flux_ocnalb_mct`
  (`woof/hex/coupled/ocnalb_e3sm.py`, opt-in): `flux_albav`'s namelist
  albedos and radiative fractions, or the net shortwave from xao's
  albedos, or the orbital albedo (`shr_orb_decl`, `shr_orb_cosz` and the
  `cosz**1.7` albedos; the orbit and the domain's coordinates passed per
  call), with E3SM's and MCT's stops. real(r8), word-exact on CUDA and
  Metal against the routine and `shr_orb_mod` compiled verbatim on MCT.
  The orbital branch calls glibc's sin, cos and asin: exact mode needs
  `WOOF_GLIBC239_LIBM64=1` and is refused by name without it; correct mode
  (the default) takes the correctly rounded ones (6 xao words of the
  orbital fixture cases differ, each by 1 ulp).
- The coupler's ocean-input accumulation, E3SM v3.2.0's `prep_ocn_accum`
  and `prep_ocn_accum_avg` over MCT's `mct_avect_accum`/`mct_aVect_avg`
  (`woof/hex/coupled/ocn_accum_e3sm.py`, opt-in): the merged x2o summed
  over the ocean's coupling window, averaged by E3SM's rounded `1/count`
  and copied back. real(r8), word-exact on CUDA and Metal against the
  routines compiled verbatim on MCT.
- One coupler interval chained (`woof/hex/coupled/interval_e3sm.py`,
  opt-in): the ported routines above, run in E3SM v3.2.0's RASM_OPTION1
  order over several coupler steps (the i2x map, the flux, the ocean
  merge and accumulation, the albedos; the window's average on the
  ocean's alarm; the o2x and a2x maps and the sea-ice merge on the sea
  ice's; then the fractions), with the components' exports scripted.
  real(r8), word-exact on CUDA and Metal against E3SM's own routines cut
  verbatim, linked and driven in that order on MCT. Like the flux, exact
  mode needs `WOOF_GLIBC239_LIBM64=1` and correct mode takes the correctly
  rounded atan (0 differing words on every fixture); the wave couplings
  are refused by name, as is the orbital albedo inside the interval (its
  orbit and coordinates are not passed through yet).
  Per-step inputs (`nextsw_cday`, `flux_epbalfact`, the runoff, land-ice
  and wave exports) go through `set_inputs`. A `seq_frac_set` stop
  comes through the chain.
- The coupled step on the spine (`woof/hex/coupled/run_e3sm.py`,
  opt-in): the interval driven over a `CoupledClock`, one coupler step
  per clock interval. The ocean's and sea ice's alarms come from their
  coupling periods, and the components are called where RASM_OPTION1
  runs them. Each hand-over is a matched exchange, refused by its
  channel's name. Word-exact against the chained oracle with scripted
  components.
- E3SM v3.2.0 coupler with MPAS v8.4.2 components, not an E3SM
  configuration (`woof/hex/coupled/hybrid_ocean.py`, opt-in): the MPAS
  v8.4.2 ocean (this fork's port) run as E3SM v3.2.0's `ocn_init_mct` and
  `ocn_run_mct` run their ocean (the clock moved to its first coupling
  alarm at start, the means reset each window, the forcing built in
  E3SM's order), with E3SM's import and export around it. E3SM's build's
  constants by default (`T0_Kelvin` 273.15, `rho_sw` 1026), or v8.4.2's
  own. real(r8), word-exact on CUDA and Metal against E3SM's import and
  export cut verbatim and compiled against v8.4.2's modules, around
  v8.4.2's forward mode. Each place E3SM's loop does something v8.4.2's
  does not is listed (`DIVERGENCES`): ported, refused by name (the
  removed Antarctic runoff, the waves, the 10 m wind, the land ice's
  'standalone' and 'data', the 3-D thermal forcing, nonzero iceberg
  fluxes, precipitation scaling, the BGC tracers) or left out with the
  reason (`Faoo_h2otemp` is sent as 0). E3SM's own MPAS-Ocean
  (`woof/hex/mpas_ocean_e3sm`): the split-explicit step
  (`ocn_time_integrator_split`, `'split_explicit'`) is word-exact in
  exact mode on every field against its oracle (`tools/e3sm_ocean_oracle`,
  E3SM v3.2.0's step compiled verbatim), with E3SM's own diagnostics
  (three edge thicknesses, the mid-step partial solve), tendencies,
  monotone tracer advection, implicit vertical mixing and coupler means,
  beside the `ocn_meshCreate` rederivation, the namelist defaults and the
  constants. Columns that start below the top are refused by name; corrections
  `woof_e3sm_framework_constants`, `woof_e3sm_ri_unset_levels`,
  `woof_e3sm_vmix_bottom_interface`, `woof_e3sm_eddy_mld_reference`,
  `woof_e3sm_ab2_filtered_thickness`, `woof_e3sm_redi_short_edges`,
  `woof_e3sm_redi_one_level_edges`, `woof_e3sm_frazil_skipped_columns`, `woof_e3sm_frazil_melt_heat`,
  `woof_e3sm_tidal_reference_day`,
  `woof_e3sm_tidal_ssh`, `woof_e3sm_tidal_source_tracers`, `woof_e3sm_wave_drag_depth`,
  `woof_e3sm_pp_background`, `woof_e3sm_langmuir_calm`,
  `woof_e3sm_gotm_redi`, `woof_e3sm_gotm_surface`, `woof_e3sm_gotm_length`,
  `woof_e3sm_gotm_length_search` and `woof_e3sm_filter_btr_tend` are on in correct mode. E3SM's
  added equations of state, pressure gradients and drags (plan E1) are
  word-exact too, case by case: the 'linear' and 'wright' equations of
  state, the 'ssh_gradient' and 'constant_forced' pressure gradients
  (the latter's cos and sin in exact mode only with `WOOF_GLIBC239_LIBM64=1`,
  correctly rounded otherwise), the 'constant_and_rayleigh', 'loglaw',
  'spatially-variable' and 'mannings' implicit bottom drags (with the
  vegetation's roughness), the explicit bottom drag, and the implicit top
  drag (under land ice). The land-ice fluxes (`config_land_ice_flux_mode`
  'pressure_only', 'data', 'standalone' and 'coupled'; the ISOMIP, Jenkins and
  HollandJenkins melt, with or without heat conduction into the ice) and the
  subglacial runoff (`config_subglacial_runoff_mode = 'data'`, at the top, the
  bottom or uniformly, and in KPP's salt flux) are word-exact under all four
  integrators (`woof/hex/mpas_ocean_e3sm/land_ice.py`). They are off by
  default. The ice shelf is a pressure on full columns: one that takes levels
  away is still refused, as are the scaling by removed ice runoff and the 3-D
  thermal forcing. Frazil ice (`config_use_frazil_ice_formation`, off by
  default; `woof/hex/mpas_ocean_e3sm/frazil.py`) is word-exact under all four
  integrators, in the open ocean and under floating ice, with or without
  E3SM's porosity. Corrections `woof_e3sm_frazil_skipped_columns` and
  `woof_e3sm_frazil_melt_heat` are on in correct mode; with the second, ocean
  and frazil together keep their heat at the ocean's own specific heat (3985; a coupled budget, at the
  coupler's 3996, is off by 0.28 % of the latent heat unless `config_specific_heat_sea_water` is 3996). Tides (`woof/hex/mpas_ocean_e3sm/tides.py`, all off by
  default) are word-exact too: the tidal potential of eight constituents
  (`config_use_tidal_potential_forcing`) in all four integrators, the tidal
  boundary (`config_use_tidal_forcing`) as a thickness source or, in
  'split_explicit' and 'RK4', set directly, and the topographic wave drag
  (`config_use_topographic_wave_drag`: JSL, ZAE or LGF). Four corrections are on
  in correct mode (CONFIGURATION.md). The full self-attraction and loading is
  refused; the scalar form is carried. The Montgomery
  and Jacobian pressure gradients are refused by name.
  The GM bolus velocity and the submesoscale eddies (plan E2a,
  `woof/hex/mpas_ocean_e3sm/eddy.py`) are word-exact too: the 'constant',
  'N2_dependent', 'Visbeck' and 'EdenGreatbatch' closures, the 'ramp' and
  'RossbyRadius' tapers, the computed or constant baroclinic mode speed,
  the Fox-Kemper submesoscale velocity, both mixed layer depths, the bolus
  vertical velocities and the cell-centred eddy vectors, computed before
  the step as `ocn_forward_mode_run` does. `betaEdge`'s cos needs
  `WOOF_GLIBC239_LIBM64=1` in exact mode. Correction
  `woof_e3sm_eddy_mld_reference` (`'column'`) gives a column shallower than
  the reference depth no reference level instead of the previous column's.
  Redi (plan E2b, `woof/hex/mpas_ocean_e3sm/redi.py`) is word-exact too:
  the 'constant', 'equalGM' and 'data' closures, the 'none', 'ramp' and
  'RossbyRadius' tapers, the neutral slopes with their slope and surface
  tapers, k33 (or `config_disable_redi_k33`), the three horizontal terms
  of `ocn_tracer_hmix_Redi_tend` with the quasi-monotone limiter and its
  count, and k33's vertical diffusivity. E3SM's per-cell loops need a mesh
  whose `edgesOnCell` agree with `cellsOnEdge`; a mesh that breaks that is
  refused by name (`config_use_Redi`). Across an edge without a
  level, or a one-level edge at a column with diagonal terms, those loops
  read outside the column: exact mode refuses the mesh (and one-level
  meshes), and correction `woof_e3sm_redi_short_edges` (`'column'`) keeps
  only the triads inside the two columns and conserves the tracer. E3SM adds the
  along-layer flux twice on a one-level edge; correction
  `woof_e3sm_redi_one_level_edges` (`'once'`) adds it once. Bryan-Lewis needs CVMix and stays
  refused. The del2, Leith and del4 momentum mixing and the del2 and del4
  tracer mixing (plan E2c) are word-exact too, unscaled or scaled by the
  reference cell width (`config_hmix_scaleWithMesh` with
  `config_hmix_use_ref_cell_width`: each edge's effective width
  `2*sqrt(mean area/pi)` over `config_hmix_ref_cell_width`, cubed for
  del4), with `ocn_meshScaling` held on its own mesh case. E3SM's Leith
  reads `meshScalingDel2` (v8.4.2's reads `meshScaling`). A del2 or del4
  viscosity that is on but not positive (E3SM's init stops) is refused by
  name. E3SM's default
  integrator, `'split_explicit_ab2'` (plan E4a,
  `ocn_time_integrator_split_ab2` and its init), is word-exact too: on a
  restart, one outer iteration of two baroclinic iterations with AB2 on the
  previous step's tendency and Coriolis term (`normalVelocityTendOld`,
  `CoriolisTermOld`), the barotropic subcycles on the bottom depth plus the
  subcycle's SSH, and the thickness recomputed from the mean of the new and
  current thicknesses; on a cold start, the init's barotropic split
  (`config_filter_btr_mode` included) and the forward-Euler first step.
  `'split_explicit'` takes the same cold start (its own init's barotropic
  split). `config_btr_solve_SSH2`, the barotropic SSH corrector, is carried
  under both and word-exact. It is refused by name under `'split_implicit'`,
  which has no such corrector, and under AB2 on a mesh with halo cells,
  where E3SM reads its work array past what it wrote. The
  frequency-filtered thickness (z-tilde,
  `config_use_freq_filtered_thickness`, with its restoring) is carried in
  all three integrators on v8.4.2's kernels and word-exact. Its diffusion
  (`config_use_highFreqThick_del2`) is refused by name: E3SM's routine reads
  pointers it never associates and crashes.
  AB2 recomputes its thickness without the high-frequency thickness that
  the tracers' vertical transport had; correction
  `woof_e3sm_ab2_filtered_thickness` (`'filtered'`) keeps it.
  `'RK4'` (`woof/hex/mpas_ocean_e3sm/rk4.py`, `ocn_time_integrator_rk4`) is
  word-exact too, with GM and Redi, the submesoscale eddies, the filtered
  thickness, a wetting factor, the prescribed velocity and thickness, and
  `config_filter_btr_mode`. E3SM takes that filter's mean from sums that leave
  out the top level; correction `woof_e3sm_filter_btr_tend` (`'column'`) takes
  the whole column's. `config_disable_vel_coriolis` takes out the planetary
  vorticity alone, as E3SM's does (before, it also dropped the momentum
  advection). The bulk surface forcing (`woof/hex/mpas_ocean_e3sm/forcing.py`:
  the wind stress with its isotropic interpolation and eddy-killing
  correction, the thickness flux with the icebergs' water, the heat and salt
  fluxes) and the short-wave absorption (`'jerlov'`, `'ohlmann00'`, the flux
  at the column's bottom and the energy fixer) are word-exact under every
  integrator (`'ohlmann00'` held under the split and AB2 steps); exact mode's
  wind stress needs the opt-in glibc 2.39 `cos` and `sin`. The caller interpolates the chlorophyll, zenith angle and clear-sky
  radiation that `'ohlmann00'` reads. The active tracers' own forcings are
  word-exact too: surface restoring (with the monthly salinity restoring at a
  constant piston velocity, whose clipped difference from the climatology is
  the caller's), interior restoring, exponential decay, ideal age and
  transit-time distribution. E3SM decays a tracer at `exp(-rate)` a second,
  as v8.4.2 does; correction `woof_exponential_decay` (`'rate'`) takes the
  rate itself in correct mode. The passive tracer groups stay
  refused. CVMix and KPP (`woof/hex/mpas_ocean_e3sm/cvmix.py`,
  `config_use_cvmix`, `config_use_cvmix_kpp`) are word-exact under every
  integrator: the 'none', 'constant' and 'BryanLewis' backgrounds, PP and KPP
  shear mixing, convection, and KPP with its three matchings
  ('ParabolicNonLocal' is E3SM's own), the Ekman and Monin-Obukhov limits, a
  fixed boundary layer, the smoothed boundary layer and the non-local flux in
  the tendency or the implicit solve. The background can also depend on latitude
  (`config_cvmix_background_scheme = 'latitude-dependent'`; correction
  `woof_e3sm_pp_background` with PP shear and any background). Langmuir turbulence can
  enhance KPP's mixing (`config_cvmix_kpp_langmuir_mixing_opt = 'LWF16'` or `'RWHGK16'`) and entrainment
  (`config_cvmix_kpp_langmuir_entrainment_opt = 'LWF16'`, `'LF17'` or `'RWHGK16'`), with waves
  estimated from the 10 m wind (`config_cvmix_kpp_use_theory_wave`) or from a wave model's Stokes drift
  in 3, 4 or 6 wavenumber partitions (`config_use_active_wave` with `config_cvmix_kpp_use_active_wave`); all
  off by default. The first takes CORE-MATH's erfc, which gives glibc 2.44's words. The second takes glibc's
  sin, cos, atan and atan2: exact mode needs `WOOF_GLIBC239_LIBM64=1`, correct mode takes the correctly
  rounded ones and an atan2 within 2 ulp. Correction `woof_e3sm_langmuir_calm` gives a cell without
  friction velocity no waves. The kernels are v8.4.2's, taken under
  CVMix's Apache-2.0 grant, with E3SM's differences behind a compile switch;
  E3SM's own CVMix commit (52aac958) is compiled into the oracle only and is
  not in this repository. E3SM reads the tracers of KPP's surface fluxes at
  time level 1 as v8.4.2 does; `woof_kpp_surface_flux_time_level`
  (`'current'`) reads the step's own in correct mode.
  GOTM's turbulence closures (`config_use_gotm`, namelist `config_gotm_namelist_file`) are an add-on in
  `optional/gotm`, off by default and in no wheel, sdist or container image. They are translated from GOTM,
  which is under the GNU GPL: with `WOOF_ENABLE_GOTM=1` the combined program is subject to the GPL if you pass
  it on to others. Without it the option is refused by name. Every closure E3SM's GOTM runs is covered
  (k-epsilon, Mellor-Yamada, the generic length scale, the algebraic ones), word-exact against E3SM's step in
  exact mode in 21 cases. Correct mode adds `woof_e3sm_gotm_redi`, `woof_e3sm_gotm_surface`,
  `woof_e3sm_gotm_length_search` and `woof_e3sm_gotm_length` (`len_scale_method = 6` gives no NaN where a layer is thicker than those below it).
  `woof_e3sm_gotm_length_search` ends that method's two searches where the parcel's energy is used up, or with the last layer; GOTM's
  rise is too short and its search downwards runs almost to the bottom (CONFIGURATION.md has the figures). CVMix
  beside it and columns of fewer than three levels are refused.
  Correction `woof_e3sm_outside_columns` (`woof/hex/mpas_ocean_e3sm/outside_columns.py`)
  clears the velocity fill E3SM's start-up leaves below the sea bed and its
  vorticity reads.
  `config_cvmix_kpp_use_enhanced_diff = .false.` is refused by name. Wetting and drying and time-varying forcing stay
  refused, as do the local time stepping integrators.
  Vertical remapping (`config_vert_advection_method = 'remap'`,
  `woof/hex/mpas_ocean_e3sm/vertical_remap.py`) needs an add-on. WOOF carries
  E3SM's z-star grids, the interface depths and the vertical velocity they
  give; the column remap itself is PPR (Darren Engwirda,
  <https://github.com/dengwirda/PPR>). PPR is free for private, research and
  institutional use, but no compensation may be received through its use, and
  it may be distributed in a commercial system only by arrangement with its
  author, so no part of it is in WOOF. To use it, read those terms, get the
  `optional/ppr` directory of this fork's branch `addon/ppr`, and set
  `WOOF_ENABLE_PPR=1` and `WOOF_PPR_DIR` to that directory. WOOF loads only
  the version whose digest it is tested with, and names its commit. With the add-on, orders 1, 2, 3
  and 5 and the three limiters run in the split-explicit, AB2 and
  split-implicit steps. RK4, a remap interval above 1 and the
  frequency-filtered thickness are refused by name with it.
  The oracle also runs at RKIND 4 (`oracle-r4.npz`: 11 cases of this lane and
  the five of the hybrid ocean), a reference for single-precision ports; the
  lane itself is binary64 only.
  `'split_implicit'` (plan E4b, `ocn_time_integrator_si` and its init and
  preconditioner) is word-exact too: stage 1's baroclinic iterations with
  the bottom depth on edges, then per large iteration the outer and inner
  barotropic SSH solves with E3SM's s-step BiCGStab ('sbicg') or, with
  partition-match mode, s-step CG ('scg') with Knuth double-double sums.
  It is held with the Jacobi preconditioner and with none, on a restart, on
  a cold start, and over three iterations of two large iterations each.
  Every solver sum is one GPU thread's sum in the oracle's serial order.
  E3SM's default preconditioner, 'ras', and 'block_jacobi' (plan E4c) are
  word-exact too, the first under BiCGStab on a restart and the second on
  a cold start. Each is the packed inverse of the barotropic operator, made
  by Reference LAPACK's DPPTRF and DPPTRI on one GPU thread and applied by
  DSPMV with one thread per row, in Reference LAPACK's order; the oracle
  links Reference-LAPACK 3.12.0's routines verbatim. Above 1200 cells per
  rank, E3SM's LAPACK build switches to Jacobi and 'scg', and so does the
  lane. The oracle holds that fallback on a 1210-cell mesh, a column
  sunk 12 m (SSH below -10 m, as under an ice shelf, which turns off the
  operator's ismf term), and
  two baroclinic iterations with one large iteration; the lane test
  catches a regrouped s-step BiCGStab scalar. In corrected mode (user decision 2026-12-17) the solver's sums are
  parallel block sums in a fixed order. The loop test runs on the device and
  the host reads it every 8 iterations, so iterations after convergence
  change nothing. The packed Cholesky inverse is formed in parallel, and
  falls back to LAPACK's routines when a pivot is not positive. CUDA and
  Metal give the same words; the result is within 1e-12 of the serial sums.
  On a 20k-cell mesh the barotropic stage goes from 0.42 s to 0.011 s on
  Metal and from 31 ms to 1.6 ms on CUDA. The 1200-cell 'ras' init goes
  from 470 s to 1.1 s on Metal and from 100-260 s to 0.47 s on CUDA. Exact
  mode keeps the serial sums and is word-exact.
- The same hybrid for the sea ice (`woof/hex/coupled/hybrid_seaice.py`,
  opt-in): the MPAS v8.4.2 sea ice (this fork's port, column package and
  velocity solver) run as E3SM v3.2.0's `ice_init_mct` and `ice_run_mct`
  run theirs. At start: `nextsw_cday`, the core's init, the coupling
  preparation, the export, then the zero import. Each window: the fluxes
  re-initialised once, the import, v8.4.2's post-atmospheric and
  post-oceanic coupling, then the steps with the counter restarted and no
  per-step finalize, then the export. The cap's constants are v8.4.2's
  stand-alone column package's. real(r8), word-exact on CUDA against
  E3SM's import and export cut verbatim and compiled against v8.4.2's
  modules. `DIVERGENCES` lists every difference. v8.4.2's ESM build
  (CCSMCOUPLED) is left out with its reason. Refused by name: Icepack,
  the forcing streams, prescribed ice, icebergs, floe sizes, waves, the
  scaled dib, the coupled BGC and aerosols, the slab ocean, restarts.
  E3SM's own MPAS-Seaice is not ported.
  are the MALI port's ocean seam: `landIcePressure`, `landIceFraction` and
  `landIceMask` (int32), liquid and solid runoff in place of one mass
  channel, and `ocn2li_floating_basal_mass_bal` back in MALI's sign
  (`landIceDraft` is a diagnostic only). Calving momentum is refused by
  name.

- MPAS-Ocean out-of-bounds reads (W09, no default word changes): a computed
  cell with `maxLevelCell < 1` is refused at mesh set-up in both modes,
  naming the cell count (zMid and KPP's surface layer index level 0, before
  the column; none of the oracle decks or presets has one). The del4
  scratch (`delsq_u`, `delsq_vorticity`, `delsq_divergence`) is zeroed, not
  left uninitialised: NaN-filled or zero-filled, every del4 oracle case
  gives the same words (a regression test holds it). The dry-edge 0/0 of
  the split step's baroclinic forcing and the barotropic transport
  (`layerThicknessEdge` summing to 0) stays as v8.4.2 writes it: no edge on
  any oracle deck sums to 0 (1,086 launches checked, 0 zero-thickness
  edges; a land edge's level 0 always enters the sum and is wet), so there
  is no corrected-mode definition.

Limits: Albany's higher-order solvers are refused by name. The sea-ice
remap computes its init geometry (frames, moments, MPAS's RBF
coefficients) itself, and refuses halo exchanges and periodic planar
meshes by name. The sea-ice column physics' time step (mushy vertical thermodynamics,
shortwave)
and the coupler pieces other than the ocean merge and the ocean's import and export are not ported. A few RKIND 8 cases need the LGPL libm
opt-in below. These are ported pieces and steps, not coupled forecasts.
Plan: [docs/mpas-coupled-roadmap.md](../mpas-coupled-roadmap.md).

### Hex atmosphere + MPAS-Ocean (X1, experimental, opt-in)

`--ocean-mode mpas-ocean`. MPAS-Ocean v8.4.2 runs under E3SM v3.2.0's
coupler on the hex atmosphere's own MPAS mesh. The mesh is culled to the
atmosphere's ice-free connected ocean by a word-for-word port of
mpas_tools' `MpasCellCuller.x`. The two models couple through E3SM's spine
(RASM_OPTION1 phases) with a copy mapper and the atmosphere's own
surface-layer fluxes (flux path B).

One command builds the ocean, its mesh, its cell map and its init:
`python -m woof.hex.mpas_ocean.global_init_v842 --atm-grid --atm-init --out-dir`.
The init comes from ETOPO 2022 and HYCOM GOFS 3.1
(`tools/fetch_mpas_ocean_init_data.py`).

With the ocean on its own card (`--coupled-ocean-device K`), the coupled
fields cross between the cards with a peer copy, ordered by events on both
streams, when the pair passes the startup peer self-test
(`woof/hex/peer_self_test.py`); otherwise they go through the host.

Every coupling window is booked: the exchange word for word; heat, volume
and salt through fixed-order double-double sums, identical on CUDA, Metal
and the host; and E3SM's `seq_diag_mct` budget tables, also word for word
and ported to the device.

- **Conservation gate.** A window passes when the exchange is exact (word
  for word, copy mapper), heat and volume are within 1e-12 of the window's
  change **or** within 1e-15 of the content, and salt is within 1e-12 of
  the content. Both numbers are kept in every window's record. The ocean
  state is r8 and a one-hour window's heat change is about 1e-6 of the
  column content, so r8 rounding alone exceeds 1e-12 of the change; the
  content criterion is what heat passes on.
- **Ian 2022, 5 days on x1.40962 (H1, 120 one-hour windows, CUDA).** All
  120 windows pass.

  | Quantity | Max | Median |
  |---|---|---|---|
  | Heat, relative to change | 5.24e-10 | 4.84e-12 |
  | Heat, relative to content | 7.48e-18 | 6.52e-18 |
  | Volume, relative to change | 9.80e-13 | 7.55e-14 |
  | Volume, relative to content | 2.07e-21 | - |
  | Salt, relative to content | 1.23e-17 | - |

- **Cold wake.** The gate "the cold wake exists" is met: significant
  cooling, beyond 3 standard errors, along the model storm's track.
  On-track minus off-track delta SST is -0.24 +/- 0.063 K (3.9 se); right
  of track -0.63 K, left of track -0.46 K; minimum -1.59 K; 56 cells
  cooled by 1 K or more. A threshold of -0.25 K, set before the run,
  missed by 0.01 K. Along Ian's NHC best track the difference is
  -0.13 +/- 0.06 K, because the 120 km model storm only reaches 995-997
  hPa and drifts southwest after 27 Sep instead of entering the Gulf. The
  ocean started from rest; a rerun from HYCOM analysis currents is a
  follow-up. The slab-ocean H0 comparison gives -0.21 K along its own
  track.
- **Wake gate's off-track reference: the storm's own basin.**
  `components/hex/tools/coupled_ocean_wake.py` now takes the off-track
  cells from the storm's basin only (`--basin storm`, the default): the
  box's water cells joined to an on-track cell through water cells in the
  box that share a mesh edge. Land separates basins, as in the IHO's
  *Limits of Oceans and Seas* (S-23). For Ian, the rule drops the 87 East
  Pacific cells in the box's south-west corner. Their SST falls by about
  0.55 K under the 120 km atmosphere's own Pacific biases (too much liquid
  cloud, too much wind), not under the storm. `--basin box` gives the
  earlier reference, and the output records the rule, the cells it
  dropped and the whole-box difference. From the HYCOM analysis start
  (main 9d7848be2, CUDA, along the model's own track), the wake is
  -0.224 +/- 0.067 K (3.4 se) in the storm's basin, against
  -0.170 +/- 0.066 K (2.6 se) over the whole box. This changes the gate's
  definition, not any model result.
- **Exchange and areas.** The exchange is word-exact on the ocean's cell areas through the copy mapper. The
  atmosphere and ocean cell areas are checked to agree to 1e-6 (the `rtol` of `CopyMapper.check_areas`), so
  cross-component area consistency is at that level, not 1e-12. A book that compared no exchange fields, or not
  every one, fails the gate; so does a zero content with a nonzero error.
- **Reproducibility.** Corrected-mode sphere runs take CORE-MATH's correctly rounded asin
  (`cr_asin_flt64.cuh`), not each backend's platform asin, so the mesh fit is the same words on CUDA, Metal
  and host. Under the opt-in (`WOOF_GLIBC239_LIBM64=1`) the run is glibc's words.
- **Opt-in.** Uncoupled runs are byte-identical to main (all 482
  variables, x1.40962, 1 h).
- **Snow and runoff (X3-b).** The frozen part of the atmosphere's
  precipitation (`sr`, as its Noah takes it) goes to the ocean as
  `Faxa_snowc`/`Faxa_snowl`, and the ocean melts it with the latent heat
  of fusion. Each land cell's runoff (the window's rise in `sfcrunoff +
  udrunoff`) goes to its nearest ocean cell over the mesh graph, as
  `Forr_rofl` and then `Foxx_rofl`. The map is a stand-in for E3SM's
  river model. `global_init_v842` writes it into the init
  (`woofRunoff*`); an init without it routes nothing. Every window's
  books compare what the land sent with what the ocean received
  (`runoff_rel`, within 1e-12; about 1e-16 measured), and heat, volume
  and salt still close with both in. Pools without `sr` export all
  precipitation as rain, word for word as before.
- **Restarts.** A restart within a window continues word for word,
  including E3SM's budget tables (fixed in X3-c: a restore before the
  run's first step used to leave those tables empty).
- **Sea ice start (X3-a, step 1).** `global_init_v842 --keep-sea-ice`
  keeps the iced water in the ocean. MPAS-Seaice v8.4.2 then starts on
  the ocean's own mesh (`woof.hex.coupled.seaice_start`). The steps are
  `seaice_init_mesh` (ported; checked against a Fortran oracle cut
  from `mpas_seaice_mesh.F`, `tests/test_mpas_seaice_mesh_init_parity.py`),
  and v8.4.2's column init. WOOF names what the ice starts from:
  - area from the atmosphere's `xice`;
  - thickness from `icedepth`, else 1 m north and 0.5 m south; the
    thickness source is pluggable;
  - snow from `snowh`;
  - one thickness category per cell, with v8.4.2's own temperature and
    salinity profiles.

  The sea ice runs BL99 thermodynamics without melt ponds, because the
  mushy layer and the ponds are not ported.
- **Coupled sea ice (X3-a, step 2; `--mpas-ocean-sea-ice mpas-seaice`).**
  That sea ice runs under E3SM's cap every window, in E3SM's RASM order.
  It takes the atmosphere's state at its lowest level, and the incoming
  shortwave split into E3SM's four bands with CORE/datm's fixed fractions
  (0.28, 0.31, 0.24, 0.17). Its melt heat, melt water and salt go to the
  ocean through E3SM's merge, weighted by the coupler's ice fraction. The
  atmosphere imports the ice fraction into `xice`, and its Noah sea ice
  takes the ice's thickness, snow depth and albedo on the coupled cells
  (MPAS's own `seaice_thickness_opt = 1`, `seaice_snowdepth_opt = 1`,
  `seaice_albedo_opt = 2` there; the albedo is the ice's four bands
  weighted by the same shortwave split, MPAS's 0.65 where the ice's
  albedos are zero at night). Over the ice it takes the ice's own
  surface (step B, E3SM's `prep_atm_merge` of `Faii_*` and `Si_t`): where
  MPAS counts a coupled cell as iced (`xice >= 0.02`) and the ice's last
  export holds ice, the ice part's sensible and latent heat and its
  evaporation are the ice's (`hfx = -Faii_sen`, `lh = -Faii_lat`,
  `qfx = -Faii_evap`), its skin temperature is `Si_t` and its emissivity
  Icepack's 0.95, which MPAS then blends with the open water's `*_sea`
  fluxes by `xice`. The export is the one the ice sent at the last
  window's end (at the start, `ice_init_mct`'s, with no fluxes yet), as
  E3SM's atmosphere takes the ice's last `i2x`. The atmosphere's
  radiation computes its own surface longwave and shortwave over the ice
  from `Si_t`, that emissivity and the ice's albedo; the ice's stress and
  2 m temperature and humidity are not imported. Each window's books
  hold the heat and water the atmosphere's slot applied over the ice
  (read back from the arrays MPAS's blend reads) against what the ice
  sent over the same cells and steps (`ifrac * Faii_*`), within 2^-22 of
  what was sent (MPAS's float32 words round the flux and the fraction
  once each; measured about 1e-9). What the ice sends where MPAS's
  threshold leaves open water is booked as `ice_unseen_*`, not gated.
  E3SM's atmosphere table takes the merged `Faxx_*` with the fractions
  in effect over the window. The ice's own books count the same fluxes.
  Over the ice, the fluxes sent to the ocean are the
  open-water ones. Every window's books recompute the merge from what the
  atmosphere and the ice sent, word for word. They also check that
  salt closes against the ice's `Fioi_salt`. Restarts carry the ice word
  for word. The ice's delta-Eddington shortwave needs
  `WOOF_GLIBC239_LIBM64=1`. Without the flag the run is refused by name.
  Without the option nothing changes: the no-ice path keeps its pinned words.
- **The ice's own books (X3-a, step 3).** With the books on (the
  default), the sea ice runs v8.4.2's conservation-check analysis member
  (`mpas_seaice_conservation_check.F`) each step and reports at the
  window's last step. It gives the energy, mass and salt totals, the
  per-step flux accumulations, and the absolute and relative errors.
  The global sums are in a fixed order. The exact mode uses one thread in
  the Fortran's loop order, word for word with the member compiled
  verbatim (the oracle in `tools/mpas_seaice_oracle`, fixture
  `tests/data/oracles/mpas_seaice_conservation`, four cases covering its
  branches). The corrected mode uses per-cell double-double terms summed
  in cell order, within 2 ulp of an exact sum. Each window's books gate
  mass and salt at 1e-12 of the change (or 1e-15 of the content). The
  member does not close energy to rounding because BL99's temperature
  solve does not: it stops iterating at |dTsf| < 5e-4 K and holds the
  column's energy to 0.9 x ferrmax (9e-4 W/m2). (The area weights are
  consistent: `scale_fluxes` divides by the same end-of-step area the
  member multiplies by.) In the corrected mode the vertical
  thermodynamics also writes that residual out, read only:
  `efinal - einit - einp` per category (the `conservation_check_vthermo`
  term), plus what `init_vertical_profile` adds before `einit` is taken
  when it resets a snow layer thinner than `hs_min`, or any layer above
  0 C, to `-rho*Lfresh` (deposition onto thin cold snow does this each
  step, about evaporation x cp_ice x T), summed with the `aicen_init`
  weights into WOOF's own pool
  (`pools["woof"]["verticalThermoEnergyUnclosed"]`). No model word
  changes. The member then adds three WOOF words beside its own: the
  accumulated unclosed energy (`woofUnclosedEnergy`), the energy content's
  double-double low word, so the change is formed from the double-double
  totals rather than from two rounded contents, and the error with the
  unclosed energy counted (`woofAbsoluteEnergyError`). That energy is
  gated like the ocean's heat: 1e-12 of the change or 1e-15 of the
  content. Measured over four 30 min windows of the X3 test start the
  closed error was 5e-16 to 1.4e-12 of the change and at most 8.5e-17 of
  the content, where the member's own error was 1e-13 to 1.2e-5 of the
  change. The exact mode keeps v8.4.2's words alone and its energy gate of
  1e-10 of the content (user decision 2026-12-16, option (b)). Restarts
  carry the member's accumulators. Nothing outside the books changes.
- **Lateral melt's heat to the ocean (correction `lateral_melt_heat`,
  on in the corrected mode; a model-state change).** v8.4.2's
  `lateral_melt` (`ice_therm_itd.F90:928-944`) shrinks the category's ice
  and snow volumes by (1 - rside) before it forms the heat flux to the
  ocean from them, while its water and salt take the volumes before the
  melt. The ocean gets rside x (1 - rside) of the melted enthalpy while
  the ice loses rside of it, so rside^2 of the column's energy leaves the
  coupled system each step with lateral melt. The correction forms the
  heat flux from the volumes before the melt. `oceanHeatFlux` moves by
  exactly rside^2 x E / dt (held in the ITD oracle cases), only where
  rside > 0, which needs a melting potential (frzmlt < 0). In the coupled
  X3 path that happens only with the ocean's frazil (opt-in), so the
  default coupled run does not change. Standalone MPAS-Seaice runs in the
  corrected mode change wherever they melt ice laterally. Exact mode
  keeps v8.4.2's words (user decision 2026-12-16).
- **The ocean's frazil reaches the sea ice (X3, opt-in:
  `config_use_frazil_ice_formation = .true.` in the ocean's namelist).**
  Under `--mpas-ocean-sea-ice mpas-seaice` the ocean's frazil is no
  longer refused (without the coupled ice it still is). The ocean's books
  carry the frazil's heat, water and salt (`ocean_frazil_j`,
  `ocean_frazil_m3`, `ocean_frazil_salt`). The export hands the ice
  `Fioo_frazil` and its latent heat `Fioo_q`, and the ice grows it a
  window later. The member books no frazil water or salt under BL99 (its
  frazil rows need mushy thermodynamics), so WOOF keeps the same two rows
  beside the member's words (`woofFrazil`, `ice_frazil_mass`,
  `ice_frazil_salt`). Mass and salt gate as before. Energy gates in the
  corrected mode with the unclosed energy counted; over the test's
  supercooled start (-2.4 C) the closed error is at most 1.4e-12 of the
  change or 8e-17 of the content, where the member's own error reaches
  5.7e-5 of the change. The exact mode gates mass and salt and reports
  the energy (`ice_energy_gate = reported`). With the frazil on, the
  ocean's `config_specific_heat_sea_water` is E3SM's namelist default
  3.996e3 unless the namelist names it (v8.4.2's Registry has 3985,
  which would leave the ocean 3996/3985 of the latent heat it hands the
  ice). That default applies only to coupled frazil with the sea ice.
  A namelist (or a prebuilt ocean) naming another specific heat under
  the coupled frazil is refused by name, since the books count the
  ocean's heat at 3.996e3.
- **Observed ice at the start (X3, the default in the corrected mode;
  `--mpas-ocean-sea-ice-obs default|prior|osisaf|nsidc`).** The coupled
  sea ice starts from an OSI SAF or NOAA/NSIDC concentration analysis
  (`woof.ingest.sea_ice_obs`, #1327), read on the ocean's cells at the
  ocean's start time. Unset is `default` (user decision 2026-12-17): the
  WRF route's chain, OSI SAF then NSIDC. A start neither covers keeps the
  prior start with a logged note. The exact mode and `prior` (old name
  `off`) read no analysis. Where the analysis covers a cell, its fraction is
  the ice's start and is also written to the atmosphere's `xice`, so the
  two agree from the first step. Elsewhere the atmosphere's `xice`
  stands. The thickness is `thickness_ladder`: `icedepth` where
  positive, else 1 m north and 0.5 m south. The start receipt records
  the analysis. A restart reads no analysis. The prior's thickness is
  the one `woof.ocean.seaice` starts ocean ice at.
- Limits: the atmosphere imports the ice's turbulent fluxes, skin
  temperature, emissivity and albedo, not its radiative fluxes, stress or
  2 m diagnostics (MPAS's radiation, surface layer and PBL keep theirs).
  The ocean's frazil is refused without the coupled ice. Multi-rank and moving-mesh restarts are refused.
- **libm (user decision 2026-12-15).** MPAS-Ocean at real(8) on a sphere,
  and so this door, runs in the default corrected mode without
  `WOOF_GLIBC239_LIBM64=1`: correctly rounded sin/cos plus the platform's
  asin, within rounding of the native words, not word-exact. Measured on
  a 642-cell sphere after 10 steps, max|corrected - glibc|/max|glibc|:
  the mesh fit `derivTwo` 9.9e-12 (CUDA), 6.7e-15 (Metal), 1.5e-12 (host),
  where the least-squares fit amplifies the asin difference; the velocity
  reconstruction about 1 ulp; the prognostic fields bitwise equal.
  Exact mode (word-exact parity with native v8.4.2) still needs the
  LGPL opt-in and is refused by name without it. This changes no
  existing default result: those runs were refused before.
- Data: ETOPO 2022 is NOAA NCEI, doi:10.25921/fd45-gt74 (public domain).
  HYCOM GOFS 3.1 is from the HYCOM consortium, who ask for credit. Both
  are downloaded to a cache outside the repository and never committed.

### Tripolar ocean exchange as `woof.globe.ocean_dyn` (exchange subset)

`woof/globe/ocean_dyn/` carries gpuwm-global 0.5.3's (Apache-2.0) `grid`, `tripolar`, `exchange` and `eos`, so the
conservative atmosphere to Murray-grid weights, the 3-D tangent-vector rotation (`to_ocean_vector`), `route_runoff`
and `coupling_books` import from the wheel with numpy and scipy only, no engine and no GPU stack. The dynamic ocean
(`model`, `driver`, `init`, sea ice) stays in gpuwm-global; `COMPLETE = False` makes the coupled door refuse by name.
Oracle words: `components/hex/tests/globe_exchange_oracle/exchange_words.npz` (regenerate with `capture.py`). No default numerics change.

## Terrain, buildings and LES

### Terrain: GEM-15 (experimental)

`terrain_source = "gem15-dtm"` or
`"gem15-dsm"` (WRF `[static.highres]`; hex `--terrain`) read Google
Research's 15 m global elevation models by range reads of verified COG
blocks, against a pinned cell index. Neither is ever the default. The data
is CC-BY-4.0, and its attribution travels with the static. It is a
preprint dataset with offsets of several metres, covers roughly 60S to 84N,
and excluded regions are refused by name
([docs/high-resolution-static-geography.md](../high-resolution-static-geography.md),
[docs/public/HIGHRES-TERRAIN.md](HIGHRES-TERRAIN.md)).

### Building morphology (opt-in input)

`woof.static.buildings` turns
GEM-15 heights (surface minus terrain, with tree and noise filters) and
open footprint files (Overture Maps, Microsoft, Google Open Buildings,
OSM; GeoJSON or GeoParquet) into per-cell building statistics on the model
grid. These are plan and frontal area indices, a height histogram, and
WRF's NUDAPT `URB_PARAM` block. Each source's licence and attribution
travel with the file. `woof buildings` builds the product for one
domain of a WPS namelist. By default its heights come only from sources
that are not ODbL (`--heights auto`): national lidar where published
(Scottish Public Sector LiDAR and the Environment Agency LIDAR Composite,
Open Government Licence v3.0), then GEM-15 (CC BY 4.0), then GHSL
BUILT-H/BUILT-S (CC BY 4.0), each filling only what the one before left
unknown; `--heights` picks one source alone, `--heights 3dbag` reads the
Netherlands' 3DBAG footprints with heights (CC BY 4.0), and `--ndsm` adds
your own surface and terrain models (for example from USGS 3DEP) first.
Before December 2026 the default heights were GEM-15 alone
(`--heights gem15`), so default products change where lidar is published
or GEM-15 has holes. Footprints are read from local files, or
fetched for the domain from the public Overture Maps release
(`--overture`, anonymous S3, cached, ODbL-1.0 with per-record source
licences recorded; `--offline` uses the cache only). Overture, Microsoft
and OSM footprints are ODbL 1.0 and are read only with `--allow-odbl`,
which puts their attribution in the product. `--overture` also
fetches Overture's `building_part` rows (`--no-overture-parts` to skip),
which carry the setbacks, crowns and spires that a podium-height building
row lacks, and `--tall-bins` keeps 20 m height bins above 300 m (off by
default). With
`urban_param_file` set, the SLUCM, BEP and BEP+BEM read that file's
`URB_PARAM` (or a `geo_em`'s) as WRF 4.7.1's real.exe and
`urban_var_init` do. This includes the SLUCM's NUDAPT arm, which matches
WRF bit for bit. Files that cannot be matched are refused
([docs/public/BUILDINGS.md](BUILDINGS.md)). For grey-zone grids (about
50-500 m), `woof buildings --split-resolved N --subgrid-output NC` (opt-in)
splits the product building by building. Buildings at least N grid
spacings across go to the obstacle product, and the rest go to a sub-grid
product whose `URB_PARAM` the canopy scheme reads. Every building pixel
lands in exactly one of the two. Both receipts carry a drag and heat
budget (plan, wall and frontal area, and volume), and it must close: in
an idealised 50-500 m ladder the frontal area is the same at every spacing
and closes exactly. With nothing resolved, or everything, the split
products are the unsplit product word for word. `urban_scale_opt` (per
domain, opt-in) then gives each column's buildings to exactly one scheme.
`1` is the per-domain rule: above `urban_scale_dx_m` (at most 500 m) the
canopy scheme runs alone on `urban_param_file`. At or below it the
obstacles run alone, with `FRC_URB2D = 0` where they have a building. `2`
runs a split's two halves on one domain, with `FRC_URB2D = 0` where every
building is resolved. Both limits equal the single-scheme runs word for
word, on CUDA and Metal.

### Resolved buildings in LES (`obstacle_opt = 1`, opt-in)

On a domain
with spacing up to 500 m, the building product becomes porous immersed
obstacles on the WRF route. Faces of solid cells are blocked (Brinkman
penalisation), partly built cells get canopy drag, and walls and roofs
get log-law stress. One fused CUDA/Metal kernel acts on the RK-stage
momentum tendencies. A street-canyon benchmark gives the H/W = 1 vortex,
and a cube benchmark gives the wake and horseshoe. Off, or with no
buildings, nothing launches and runs are bit-identical. Regional grid
only; split grids (`[devices] count > 1`, streamed tiles) run it, each
window cropping the domain's masks, `obstacle_heat_opt = 2`'s facets
included. With `obstacle_heat_opt = 1` (WRF route) the facades and roofs
exchange sensible heat at fixed temperatures through WRF BEP+BEM's
`flux_wall` and `flux_flat`, word for word against a gfortran oracle. A
canyon wall heated 10 K gives about 58 W/m2, a closed heat budget, and the
published vortex response. With `obstacle_diffusion_opt = 1` (WRF route,
LES closure) the sub-grid scalar fluxes through the solid cells' faces are
zero, so theta, moisture, TKE and chem no longer diffuse through walls. With
`obstacle_heat_opt = 2` (WRF route, correct mode) the facades and roofs are
facets with live temperatures: a four-layer slab per surface from a
materials table, the Louis wall function, conduction to indoor air,
direct and diffuse shortwave with ray-marched obstacle shadows and sky
view factors, longwave to sky and ground through the same view factors,
and checkpoint records keyed by face. The hex (MPAS) dycore takes the same option
on both hex routes, WOOF-physics and the default MPAS suite (`woof hex
forecast --obstacle-opt 1`, product
from `woof buildings --hex-mesh`, global or limited-area), with the heat
too (`--obstacle-heat-opt 1`: a hex canyon wall heated 10 K gives about
60 W/m2 and a closed budget; the vortex response is in BUILDINGS.md; the suite route refuses a native-file
restart, the fast dycore, a moving region, `--samehost-devices` and
`--hosts`; `--obstacle-heat-opt 2` runs the facet energy balance there, slabs keyed by face),
on the Voronoi
edges and w faces: a cube on a test sphere at 15 cells per H reattaches
at 1.80 H. A real-data check over Manhattan places the model's
buildings at their footprint heights (r = 0.99 at 25 m). In lower and
midtown Manhattan, 50 m resolves 59% of buildings and 25 m resolves 77%;
50 m leaves only about a third of the street area fully open, against
nearly half at 25 m. A two-hour rerun on Overture footprints finds a
street-canyon vortex in 43-45% of canyons at 25 m, against 30-39% at
50 m and none without buildings. The same case runs on Metal through
`woof sim`, about 2.4 times slower than a shared A6000. A domain with
buildings (or an urban canopy under LES) takes bare-earth 3DEP terrain instead of the sub-km
GLO-30 default, which has the buildings in it, and is refused outside
3DEP unless a terrain source is named. At 10 m the LES leaf is bound by
GPU memory bandwidth, not by kernel launches. In WRF's arithmetic a
larger dt inflated the near-ground w variance (+128% at 0.15 s against
0.075 s), because the sixth-order filter's damping per second goes as
1/dt. Correct mode's per-second filter (`diff_6th_rate_per_second`,
FQ20) removes that bias. The measured cost
split and
the ranked speed levers are in `docs/dev/URBAN-LES-SPEED.md`.
The innermost (LES) domain may run Kessler (`mp_physics = 1` in its
`[[domain]]` table) while its parents keep Thompson or another scheme.
That makes the 10 m leaf 1.3x faster on CUDA and 1.6x on Metal, inside
the noise floor for a dry or nearly dry case; the parent's ice and
numbers are dropped at the edge. Thompson in the leaf stays the default.
A full-depth leaf takes the mixed-edge matrix, two-way or one-way; a
partial-depth band takes the same mapping one-way, or two-way for Kessler
under Thompson (below). Two-way under Thompson (`mp_physics` 1 under 8), at
either depth, the parent keeps its own ice, snow, graupel and ice number.

Under a full-depth nest the parent's microphysics is also held on the
columns the nest feeds back (`nest_keeps_parent_ice`, on in correct mode).
Otherwise the parent freezes the nest's supercooled water, keeps the ice and
is handed the water again: a supercell went non-finite in 90 steps. Rain on
the parent under the nest is the nest's, equal to its mean over each parent
cell. The kept ice moves with the wind but does not fall, melt or grow until
it leaves the nest, so the nest suits storms less well than Thompson does.

| two-way nest under a Thompson supercell, 2 h | water error, share of the rain | total rain | ice at the end |
|---|---|---|---|
| Kessler, parent's ice kept and microphysics held | +4.6% | 1.09e11 kg | 2.00e10 kg |
| Kessler, parent's ice zeroed (exact mode, and before) | -2.0% | 1.02e11 kg | 1.86e10 kg |
| Thompson | -0.3% | 0.97e11 kg | 2.41e10 kg |
| Kessler in nest and parent, for comparison | +2.8% | 0.99e11 kg | none |

Kessler alone, without a nest, gave +3.1% in the same storm, so most of the
first row's error is Kessler's own. A second storm (straight wind shear, 90 min) gave +10% against -0.8% with
Thompson in the nest; an ice cloud without rain closed to 3e-6 of its water
in 90 min. Use Thompson in a nest that must close the water budget of a deep
storm.

A two-way WSM5 nest (`mp_physics = 4`) has the same rule for the graupel and
hail of its parent. Water error under Thompson, as a share of the rain:

| | supercell, 2 h | second storm, 90 min |
|---|---|---|
| graupel kept and microphysics held | +1.6% | +5.7% |
| graupel zeroed (exact mode, and before) | -1.1% | -10.8% |

With the graupel kept but the parent's microphysics still running, the
supercell went non-finite after 130 steps. The ice cloud without rain closed
to 5e-7 of its water.

### Chem kept out of resolved buildings (`obstacle_opt = 2`, opt-in)

This is `obstacle_opt = 1` plus chem moved out of solid cells at every
chem step. Each solid cell's chem goes to the open cells beside it, or to
the roof air if it is inside a block. The move conserves mass, so smoke,
dust or PM2.5 emitted under a footprint, or diffused through a wall, ends
up in the street. Chem sets that need `mixing.vertmx` now also run in a
PBL-free LES domain (`diff_opt = 2`, `km_opt` 2/3), with WRF's zero
`exch_h`. A synthetic street canyon with a line source checks that no
tracer stays in the buildings, that mass is conserved to 1e-5 and that
no value goes negative.

### Height-dependent resolution

a partial-depth two-way nest, fine near
the ground and coarser aloft, on WRF and (dynamics only, dry or moist,
no column physics) on MPAS; and
WRF's live vertical nesting (`vert_refine_method = 2`), with an opt-in
log-law share of the parent's first layer at the child's lateral faces
(`nest_loglaw_fill = 1`, [LES.md](LES.md)).  On WRF the band
(`partial_nest = { k_top = ... }` on a child `[[domain]]`) runs on the
idealized tree and on `woof go`'s real-data domain tree: map factors, the
child's land surface rebuilt on its truncated column, radiation on an
extended column to the model top, and two-way feedback below the
interface plus WRF's surface feedback.  The interface must be a
pure-pressure level (at or above `etac`), above 12 km under a parent with
deep cumulus, and below a `damp_opt = 3` layer.  The real-data band needs
a fixed clock (`woof domain ... --clock fixed`). Its child takes
either `diff_opt = 1` with `km_opt = 4`, or an LES
closure (`diff_opt = 2`, `km_opt` 2 or 3, no PBL scheme) for an urban
LES leaf: TKE stays the band's own (WRF does not force it on nests
either), the interface is a lid for the closure's vertical fluxes, and
resolved buildings (`obstacle_opt`) must stay below the band's top zone.
A band may run another microphysics scheme than its parent (Kessler in
an LES leaf) one-way, when the edge maps the band's species name for
name. A Kessler band under a Thompson parent (`mp_physics` 1 under 8) also
runs two-way (`feedback = 1`, in `[experiment]` and in the band's own
table, where it is the default): it feeds back vapour, cloud and rain, the
parent's rain number is diagnosed from the band's rain, and the parent
keeps its own ice, snow, graupel and ice number. **Do not run that pair
two-way with `carry_fallout = false` (below) where cloud or rain in the
band can be colder than 0 °C.** The
parent freezes that water every step and keeps the ice, and the band's
next feedback puts the water back, so water is created: in a supercell
with the interface at 8.6 km, graupel reached 0.2 kg/kg and the run went
non-finite after 8 minutes. Loading such a band prints a warning. In deep
convection leave `carry_fallout` on, set `feedback = 0` on the band, or run
the parent's scheme in it. Without the key the two-way pair is meant for
bands whose ice stays above them: parent snow that melts below the interface is overwritten by the band's rain at the
next feedback, and the band's radiation does not see the parent's ice
cloud above it. A tree with bands
writes checkpoints and resumes (`--restart`) word for word; it does not
start from a WRF restart file (wrfrst). `woof check` and the memory
preflight price what a band holds beside its nest: the shortened state, the
radiation's full-depth column, the interface coupling and the fallout below.
Before, a band was priced as a full-depth nest, which was too low.

**Rain and ice that fall through a band's interface (WRF route):
`carry_fallout` in the band's `partial_nest` table, on by default in correct
mode with the schemes below.** A band covers the
column below its interface. Without the key what falls from the parent's levels
above never enters the band, and with `feedback = 1` the band then overwrites
the parent's levels below, so that water is gone. With the key the parent's
fallout through the interface enters the band's top level during the same
parent step, species by species with the numbers (and, for 38, the graupel
volume) that fall with them. It runs with Thompson (`mp_physics` 8, 28 or 38),
Morrison (10), WSM6 (6), WSM7 (24), WDM6 (16), WDM7 (26), Lin (2), Goddard (7 and 97)
or Kessler (1) in band and parent, and with Kessler under
Thompson 8, where everything enters as rain and the band's top level gives up
the heat of fusion. WSM3 (3), WSM5 (4), WDM5 (14), SBU-YLin (13) and NSSL two-moment (18) also take it
when the key is set; the default is off there, and loading such a band says so. With Milbrandt-Yau (9),
with any other scheme, with Thompson 28's
`thompson_version = "wrf_39_noaa"`, and with WDM7's
`wdm7_rain_fall_conserves_water = false` under `wdm7_version = "wrf_481"`, the default is off and `carry_fallout =
true` is refused by name. **Use a full-depth nest for those schemes in
storms**: loading such a band prints a warning with the size of the loss,
which for a two-way WSM6 band, before WSM6 was supported, was 77% and 185% of
the rain in the two storms below. In exact mode, or with
`woof_quirk_corrections = "none"`, the default is off.
`carry_fallout = false` turns it off. With the key unset, a resumed run
keeps the setting its checkpoint was written with; a configuration that sets the
other value is refused.

| two-way Thompson band, 333 m under 1 km, interface at 8.6 km | water error, share of the rain | rain at the ground under the band |
|---|---|---|
| supercell, 2 h: key off | -21.8% | 1.23e10 kg |
| supercell, 2 h: key on | -1.7% | 1.96e10 kg |
| supercell, 2 h: full-depth nest | -0.3% | 2.06e10 kg |
| second storm (straight wind shear), 90 min: key off | -40.0% | 5.98e9 kg |
| second storm, 90 min: key on | +1.7% | 9.30e9 kg |
| second storm, 90 min: full-depth nest | -0.8% | 9.37e9 kg |

The other schemes in the same two storms, water error as a share of the rain:

| two-way band | supercell: off / on / full-depth nest | second storm: off / on / full-depth nest |
|---|---|---|
| Morrison (10) | -31.9% / +2.3% / -0.4% | -63.4% / +3.1% / -0.1% |
| aerosol-aware Thompson (28) | -17.6% / -2.2% / -0.4% | -31.7% / +0.8% / -0.9% |
| hail-aware Thompson (38) | -36.4% / -0.2% / -0.1% | -79.4% / +0.9% / +1.4% |
| WSM6 (6) | -77% / -2.4% / +0.5% | -185% / +2.2% / +2.8% |
| WSM7 (24) | -23.9% / -1.9% / -0.1% | -61.2% / +1.0% / +0.5% |
| WDM6 (16) | -19.4% / -0.9% / +0.5% | -196% / +6.0% / +5.1% |
| WDM7 (26) | -22.7% / -0.04% / +0.2% | -111% / +3.4% / +3.0% |
| Lin (2) | -29.3% / -2.4% / +0.03% | -66.7% / -3.8% / +0.5% |
| Goddard (7) | -28.9% / +2.8% / +0.2% | -82.3% / +1.6% / -1.8% |
| Goddard (97) | -20.0% / +4.6% / +0.3% | -188% / +0.03% / -4.8% |
| WSM3 (3), off by default | -8.9% / +9.9% / +1.4% | -355% / -3.5% / +2.3% |
| WSM5 (4), off by default | -5.6% / +4.6% / +0.7% | -191% / +5.6% / -8.8% |
| WDM5 (14), off by default | +15.7% / +38.9% / +3.1% | -1052% / +98% / +42% |
| SBU-YLin (13), off by default | -13.2% / +13.5% / +0.3% | -297% / +26.8% / +6.3% |
| Milbrandt-Yau (9), the key is refused | +16.4% / stopped / +12.5% | -77.7% / not run / +8.1% |
| NSSL two-moment (18), off by default | -14.2% / +6.4% / -0.2% | -46.0% / +0.5% / -0.8% |

The second storm rains little with WSM3, WSM5, WDM5 and SBU-YLin (0.6e9 to 3.9e9 kg),
so its shares are large there. In the supercell a band with one of the schemes
that are off by default gains water with the key on. Milbrandt-Yau gains water in
a full-depth nest: WRF 4.8.1's own scheme makes that water.

**Use a full-depth nest where hail or graupel near the interface matters.** With the key, the largest hail
and graupel within two levels of a band's top can pass both the full-depth nest's and that of the band without the key for
some minutes. In the supercell above, for four schemes (a run and its repeat with a start changed by up to
1e-4 K; "above both" counts only what exceeds the difference between the two):

| within two levels of the interface | largest value: key on / off / full-depth nest | above both for | by up to | repeat differs by up to |
|---|---|---|---|---|
| WDM7 (26), hail in the parent | 23.8 / 21.3 / 15.3 g/kg | 20 min, later 7 min | 6.9 g/kg | 2.6 g/kg |
| WDM6 (16), graupel in the parent | 18.1 / 16.1 / 14.5 g/kg | 6 min, then three spells of 3.5 to 6.5 min | 3.4 g/kg | 1.1 g/kg |
| WSM7 (24), hail in the band | 24.4 / 22.8 / 15.9 g/kg | 16 min, later 4 min | 4.0 g/kg | 1.1 g/kg |
| Goddard (7), graupel in the parent | 3.2 / 2.1 / 2.5 g/kg | 8 min, later 3.5 min | 0.45 g/kg | 0.37 g/kg |
| Goddard (7), hail in the parent | 14.1 / 16.3 / 14.4 g/kg | 4.5 min | 2.1 g/kg | 1.5 g/kg |

All values stayed bounded and every run finished. With WDM6, WDM7 and WSM7 much of the excess over the
full-depth nest is there without the key too. The key stays on by default with these schemes, because without it
the band loses far more water. The water error as a share of the rain, supercell / second storm:

| two-way band | key on | key off | full-depth nest |
|---|---|---|---|
| WDM6 (16) | -0.9% / +6.0% | -19.4% / -196% | +0.5% / +5.1% |
| WDM7 (26) | -0.04% / +3.4% | -22.7% / -111% | +0.2% / +3.0% |
| WSM7 (24) | -1.9% / +1.0% | -23.9% / -61.2% | -0.1% / +0.5% |
| Goddard (7) | +2.8% / +1.6% | -28.9% / -82.3% | +0.2% / -1.8% |

**Use a full-depth nest with Milbrandt-Yau in storms.** With the key, hail and
graupel grew without limit at the band's top: 1.2 kg of hail per kg of air after 18
minutes of the supercell, and the run stopped. The cause is not known yet. So `carry_fallout = true` is refused there, and
a checkpoint written with it cannot be resumed.
Without the key the run finishes, but graupel peaks higher: at
0.031 and 0.055 kg/kg in two runs of the supercell, against 0.012 in the
full-depth nest.

A WSM6 band also needs a change in its own call. WRF's WSM6 deletes what falls
in the top two levels of a column: its remap looks for the level above and
stops one short. A full-depth column has nothing falling there; a band's top is
inside the storm. With `carry_fallout` the band's call keeps that water. Every
other WSM6 run, and a band without the key, keeps WRF's words. Of two WSM6
bands with different `k_top` over the same parent columns only the first
takes the fallout; the other warns when it is loaded. WDM5, WDM6 and WDM7
delete the same water in their top two levels and get the same change with the
key; WSM3, WSM5 and WSM7 do not delete it. Lin, both Goddard schemes and SBU-YLin
never let the top level of a column fall, so what entered a band there would
stay; with the key it falls. The WSM and WDM schemes, Lin,
Goddard and SBU-YLin sum their fallout in a kernel unit of their own, compiled
only for a parent with such a band. NSSL's falling cloud ice and droplets are
not in WRF's rain total, so its water budget has a small gap in any nest.

No other scheme is supported in a partial-depth nest: rain and ice that fall
through its top are lost. Among them are UDM (27), spectral bin (30), Jensen-Ishmael (55), NTU (56),
CAM-MG (11), NSSL one-moment (19 and 21), Ferrier (5, 15 and 95). Use a
full-depth nest with them.

With Thompson 8, graupel is 98% of what falls through in the supercell, and 79% in the second
storm (snow 20%). Its melting also cools the band, which a band without the
key misses. With `feedback = 0` the parent keeps its water, but the band's own
rain is too low without the key (1.38e10 against 1.93e10 kg in the supercell).
Hex bands run no column physics, so nothing falls in them.

A two-way Kessler band under Thompson with the key on also holds the
parent's microphysics on the levels and columns it feeds back, as a
full-depth Kessler nest does (`nest_keeps_parent_ice`, on in correct mode).
The pair then runs through deep convection, and closes the water as well as
the full-depth Kessler nest: +4.4% of the rain against +4.6% in the
supercell, +10% against +10% in the second storm. Use Thompson in a band that
must close the water budget of a deep storm. The parent's radar reflectivity
under the band stays its own scheme's.

### Box perturbation of LES nest faces (`box_perturbation`, opt-in)

A one-way LES child is fed smooth parent air and must grow its own eddies
while that air crosses it. `inflow_perturbation` seeds that with cell
perturbations of theta on the relax rows of the inflow faces.
`box_perturbation` is the other method: random theta forcing in boxes just
inside every chosen face (DeLeon et al. 2018; Ma & Senocak 2023), as ERF's
box perturbation (BSD-3; notice in NOTICE). It is a per-domain
`[[domain]]` key on the WRF route, CUDA, Metal and CPU.

- `box_perturbation = "source"` adds the box rates to the theta tendency on
  every RK stage; `"direct"` adds rate x dt to theta at the start of every
  child step. Both give each box its full amplitude once per refresh.
  `"off"` (the default) builds nothing: results are byte-identical.
- `box_perturbation_faces`: `"all"` (default), `"inflow"` (faces whose mean
  normal wind enters, re-read at every refresh) or a list such as
  `"west,south"`.
- `box_perturbation_layers` and `box_perturbation_offset`: box rows inward
  from each face, and cells between the face and the first row; one value,
  or four for west, east, south, north. The offset defaults to the child's
  `relax_zone`. West and east strips span the face; south and north stop at
  them, so no corner cell is forced twice.
- `box_perturbation_box_cells = [h, v]`: box size in cells (along, into and
  up, h x h x v). Empty (default) sizes it from the depth: height about
  depth / 8, length and width twice the height.
- `box_perturbation_depth`: forced depth (m). 0 (default) reads the parent's
  PBLH over the child footprint at each force, and needs a parent PBL
  scheme; a positive depth works under any parent.
- Amplitude, Ma & Senocak (2023) Eq. 8: `dtheta = Ri Um^2 / (g H / theta_ref)`
  per box, with `Um` the box-mean wind, `H` the box height,
  `Ri = box_perturbation_richardson` (0.042) and `theta_ref` (300 K).
  `box_perturbation_intensity > 0` is the pseudo-gravity option: every box
  gets `intensity x theta_ref` whatever its wind or size.
- Each face refreshes after its boxes' mean wind crosses one box diagonal,
  +/- 10 %. Each cell draws uniform [-1, 1) from Philox keyed on the seed,
  domain, face and refresh count; the face's forcing sums to zero.
- Not covered: the top face (ERF does not force it either), streamed or
  split children (refused by name), hex. A run resumed from a checkpoint
  redraws every face at the resume, so it is not bitwise the unbroken run.

Fetch receipt (`tools/box_perturbation_fetch_receipt.py`: a dry CBL under an
8 m/s westerly, 300 m YSU parent, 100 m LES child, two hours, `var(w)` at
mid-CBL averaged over the last 30 minutes, parent PBLH 1.36 km; Metal run).
D90 from the west face, by the inflow fetch meter's rule: no seeding 2.4 km,
`inflow_perturbation` 1.9 km, `box_perturbation = "source"` 2.0 km,
`"direct"` 2.1 km. At 1.5 km from the face `var(w)` is 0.75, 0.77, 0.87 and
0.87 m^2/s^2. This parent already resolves some convection, so the unseeded
fetch is short; the box modes put more energy near the face than the cell
method and reach the plateau about as soon.

### Terrain drag on nests

As WRF's geogrid does for every domain, a nest
present from the start builds the sub-grid orographic statistics its own
`topo_wind`, `gwd_opt` (ELVMAX under `gwdo_version = "wrf_480"`) and
`kim_tofd` read, so these run on a child `[[domain]]`; `kim_tofd` and
`tofd_factor` are per domain, as in WRF. A moving or spawned nest that
sets any of them is still refused before preparation.

## Data assimilation and observations

### DA tables and a word reference without CuPy

WOOF-RDA's host-only table builders run on a machine with no CuPy:

- `woof_rda.engines.fast.mpas_tables` holds the MPAS geometry tables
  (`mpas_geometry_tables`) and the regional synoptic grid
  (`regional_synoptic_tables`); `MpasGpuGeometry` and `SynopticCoarseB` upload
  exactly these arrays. The spherical synoptic block and the localisation
  builders of `global_vr_support` and `balanced_hybrid_b` already imported
  without it.
- `woof.hex.stochastic.PointHarmonics(..., xp=numpy)` builds the recurrence
  tables and `basis` on the host. Pattern synthesis stays a device kernel. On
  the stored sample (200 points, degree 24) the host basis differs from the
  card in 0 of 124,800 words; the two use different math libraries, so words
  are not promised.
- `woof_rda.engines.fast.rdab_reference.MultiScaleMpasBReference`, and
  `woof.hex.var.bmatrix.RdaB(..., reference=True)`, apply RdaB's filter and
  normalisation on NumPy, with the kernels' fused multiply-adds and subnormal
  flushing written out. On an NVIDIA card their words equal the CuPy kernels'
  for the cases in `tests/test_rda_host_tables_gpu.py` (a level-2 sphere, with
  and without a boundary rim, 6 levels, shortened filter scales); Metal is not
  compared. The reference has no synoptic block, and the words are tied to the
  compiler's fusing of the current kernel source.

Nothing picks these by itself. With CuPy installed, `RdaB` and
`PointHarmonics` run as before; without it, the device paths refuse.

### A plan, not yet code, for gradients and hybrid physics

[docs/dev/DIFFERENTIABLE-HYBRID-PLAN.md](../dev/DIFFERENTIABLE-HYBRID-PLAN.md)
studies gradients of a forecast's fit to observations and opt-in
neural-network column physics. woof has no adjoint or autodiff code today.
The plan starts with adjoint-free sensitivities (finite-difference and
ensemble), then one differentiable column scheme, NN physics through the
existing column seams, and later a WRF dry-core adjoint checked against
WRFPLUS. Default runs are not changed.
The first tools exist (experimental, reached only through `woof grad`):
`woof grad obs` reads a forecast window's surface, upper-air, aircraft
and radio-occultation observations from the bkr/obs stores, and
`woof grad cost` scores a WRF or hex history against them as an
error-weighted observation cost `J_o`, pairing each observation with the
nearest history frame and freezing the accepted set so perturbed runs
are scored on the same observations. `woof grad direction`,
`woof grad perturb` and `woof grad fd` give finite-difference
sensitivities of `J_o`. They write a perturbed restart state, continued
with `woof go --restart` (WRF route) or `--restart-from` with
`--da-analysis` (hex), and turn the scored plus and minus runs into a
derivative, per scale and per observation type. `woof grad members`,
`woof grad ens`, `woof grad letkf` and `woof grad efso` give ensemble
sensitivities and each observation's impact on the forecast cost
(EFSO), using the LETKF's own weights ([docs/grad.md](../grad.md)).
An opt-in `--mcica-seed-mode cell` (`woof go`, hex forecast door, or
`WOOF_MCICA_SEED_MODE`) freezes RRTMG's McICA cloud seeds to a hash of column
and call time, removing the +-5 J seed noise that one pressure ulp adds to a
leg; the default keeps upstream's pressure-digit seeding byte for byte, and
RRTMGP refuses the mode.
On a regional case, the finite-difference and ensemble sensitivities
agree in sign and pattern on the WRF route at 9 km and at 3 km, though
ES and EFSO at the most-correlated points overstate magnitudes by about
2-8x; an independent member set is within about 0.3-3x. On hex they are
dominated by noise at 12 km as well as at 3-5 km, so the problem is the
route, not the resolution. Later gradient work may use 3 km on the WRF
route, and hex gradient work waits on a diagnosis (plan, gate G0 and
P0.5).
`woof.grad.bridge` hands woof's arrays to PyTorch and back: DLPack with
no copy on CUDA (with a stream handoff), no copy from Metal into
torch-MPS and one device copy back, and a refusal for any unnamed copy or
any shared view that autograd could see overwritten
([docs/grad.md](../grad.md#the-tensor-bridge)).
`woof.grad.kessler` is WRF's Kessler warm-rain scheme written in PyTorch,
so autograd gives its tangent-linear and adjoint for a column batch. It
is checked against woof's own `kessler_column` kernel on the WRF oracle
fixture, passes the dot-product test (float64 to 1e-15, float32 to 1e-7
on CUDA) and runs as a column model on the NN seat. Its backward pass
costs 8x the kernel eager and 4-5x compiled on CUDA, so the 3x cost gate
is not met. `tools/grad_kessler_g1.py` measures all of this
([docs/grad.md](../grad.md#a-differentiable-scheme-kessler)).
The WRF dry-core adjoint has started, kernel by kernel
([docs/dev/P3A-WRF-DRYCORE-ADJOINT.md](../dev/P3A-WRF-DRYCORE-ADJOINT.md)).
`woof.grad.wrfplus` has the tangent-linear and adjoint of the acoustic
`advance_uv` in binary64 (CUDA, host) and binary32 (CUDA, Metal). They
pass the dot-product test to 1e-15 and agree with WRFPLUS 4.7.1's
`g_/a_advance_uv` to about 1e-16, using a driver in
`tools/wrfplus_oracle`. `advance_w` with `calc_p_rho` (woof's
`advance_w_phi`) follows the same pattern: dot-product test to about
1e-14, WRFPLUS `g_/a_advance_w` and `g_/a_calc_p_rho` to about 1e-15,
and the float build reproduces the strict primal's words, with map
factors too (`advance_w_phi_msf`, against WRFPLUS with msftx = msfty =
msft). The `damp_opt=3` implicit w damper is linearised too (heights
from the geopotential, the column mass and WRF's w_save active),
matching WRFPLUS's own damper to 1e-12; the step TL/AD runs with it,
but not with the fork's `noaa_wrf39` upper-wind limiter. `calc_coef_w`
(woof's `calc_coefs`: c2a and the implicit w factors) matches WRFPLUS
`g_/a_calc_coef_w` to about 1e-15. `advance_mu_t` (woof's
`advance_mu_th` and the specified-frame mu/theta/muts update) matches
WRFPLUS `g_/a_advance_mu_t` and `g_/a_spec_bdyupdate` to about 1e-15,
with map factors. `small_step_prep` with `calc_p_rho` and
`small_step_finish` (woof's `small_step_init_*`/`_finish_*`) match
WRFPLUS within the oracle test's 1e-12, and a chained test checks whole acoustic
substeps. The RK-stage glue (`calc_p_rho_phi`, `rk_step_prep`'s
`couple_momentum` and `calc_ww_cp`, `rk_addtend_dry`, `set_w_surface`)
matches WRFPLUS within 1e-12 and, in strict mode
(`GPUWM_WRF_EXACT=1`), the primal word for word. A
chained test runs one whole RK stage with the big-step tendencies held.
Flux-form advection (woof's strict `flux_div_{scalar,u,v,w}`, WRF
`advect_scalar/u/v/w`) has its TL/AD for periodic, open and specified
boundaries, map factors, horizontal orders 3-6 and vertical orders 2-6.
It matches WRFPLUS `g_/a_advect_*` to about 1e-16 on the points where
woof and WRF compute the same thing (see the design note), and the float build
reproduces the strict primal's words. The big-step pressure gradient
and buoyancy (woof's strict `slow_pgf` and `slow_buoyancy`, WRF
`horizontal_pressure_gradient` and `pg_buoy_w`) follow, with the lid,
open and specified boundaries, map factors and hybrid levels, and so
does the geopotential tendency (`slow_geopotential`, WRF `rhs_ph`) for
every `h_sca_adv_order`, the Coriolis and curvature terms
(`coriolis_curvature`, WRF `coriolis` and `curvature`) on rotated
grids, the `w_damp` vertical-velocity limiter, and the lateral-boundary
relaxation and specified zone (woof's strict `state_relaxation_multi`,
WRF `relax_bdy_dry` and `spec_bdy_dry`, with the boundary tables'
adjoint as an output) and its end-of-step and acoustic frame updates
(`finalize_state_field` and `advance_specified_phi_w`, WRF
`spec_bdy_final`, `spec_bdyupdate_ph` and `zero_grad_bdy`). In binary64 they match WRFPLUS to about 1e-15
on non-hybrid cases (WRFPLUS has no hybrid coordinate; the exclusions
are listed in the design note). The comparison found a lid bug in
WRFPLUS's own pressure-gradient adjoint and, in its `rhs_ph`, a heap
overrun in the order-3/4 adjoint and a short interior loop on bounded
axes, all described in the design note.
The binary32 adjoint costs 3.2-5.0x the forward acoustic kernels,
0.85-3.2x the glue, 3.3-4.5x advection, 1.3-4.4x the big-step
tendencies and 2.5-3.7x the lateral boundaries. The kernels chain into
one strict dry step (`woof.grad.wrfplus.model`, periodic or with
specified lateral boundaries, with Coriolis, curvature and map factors;
the boundary tables are inputs whose adjoint it returns) whose binary32 base state reproduces
`dycore.step` word for word, and whose binary64 dot-product and
finite-difference tests pass. Measured at 200x200x49 on an A6000, the
step's adjoint sweep costs 3.3x the forward step, and 4.8x with its
taped forward recompute through a base-only build of the kernels
(details in the design note). A window driver
(`woof.grad.wrfplus.window.Window`) runs the forward, TL and adjoint
over N steps with checkpoints, and takes adjoint forcing at
intermediate states for 4D-Var. Its TL can start from part of the
state, with the rest zero, as WRFDA's TL start does
(`Window.tl(dx0, partial=True)`). It can also linearise about a
supplied trajectory instead of its own dry rerun, as WRFPLUS does
about the nonlinear run's states (`Window.forward(trajectory=...)`).
The step also covers a moist state without microphysics (qv, qc and
qr: calc_cq, the moist pressure gradient, buoyancy and diagnosis,
sumflux and the non-PD scalar update, and qv's boundary rows with
flow_dep_bdy for qc and qr). The forecast path does not import any of
it. With moist_adv_opt 1 (WRF's default) the last RK stage runs the
positive-definite scalar advection (`woof.grad.wrfplus.pdadv`, WRF
`advect_scalar_pd`, v_sca_adv_order 2, 3, 4 or 6). Its binary32 base
reproduces woof's strict PD stage word for word. It matches WRFPLUS
4.7.1's `g_/a_advect_scalar_pd` to about 1e-15 on non-hybrid levels,
and the finite differences of WRF 4.7.1's nonlinear routine on hybrid
ones. The TL/AD take the base state's limiter branches.
v_sca_adv_order 5 with PD is refused: woof's strict path there is the
HRRR fork's vertical arm, not WRF's.
The step also covers WRF's diff_opt 1 / km_opt 4 horizontal mixing
(`woof.grad.wrfplus.diffusion`, bound into the step on periodic and
specified domains, dry or moist, word for word against
`dycore.step`): the deformation (WRF
`compute_diff_metrics` + `cal_deform_and_div`) and `smag2d_km`'s
xkmh/xkhh with the 10 * mlen
cap. Their binary32 base reproduces woof's strict `wrf_smag_deform` and
`wrf_diff_opt1_km4` word for word, and they match WRFPLUS to about
4e-16, except at the top level of a periodic seam, where WRF keeps a
cold-zero slope and woof the true one. WRFPLUS's `a_cal_deform_and_div`
overruns its y tapes on a periodic y axis, so the oracle build carries a
small patch (`tools/wrfplus_oracle/wrfplus-deform-tape.patch`, tapes from
`jts`) and the fully periodic case is graded for the AD too. The rows that use them
(`hd_tl/hd_ad`: WRF `horizontal_diffusion` for u, v, w and scalars,
`horizontal_diffusion_3dmp` for theta) reproduce woof's strict
`wrf_diff_opt1_horizontal` and match WRFPLUS to about 1e-16.
diff_opt 2 with km_opt 3 or 4 (dry, no PBL or surface layer) is bound
too: `horizontal_diffusion_2` and `vertical_diffusion_2` with its
isfflx 0-2 surface terms, and the coefficients (`smag2d_km` with its
terrain-slope limiter, `calculate_N2` and `smag_km`), each reproducing
woof's strict kernels word for word and checked against FD of WRF
4.7.1's own routines.
The step also covers WRF's external-mode filter (`emdiv > 0`, WRF's
default 0.01): advance_uv's damping term from the column-mass tendency
the previous acoustic substep wrote, carried between substeps and
stages and reset on the first RK stage. It reproduces `dycore.step` word
for word, and the substep chain matches WRFPLUS 4.7.1 to 1e-12 on the
terrain-following coordinate (WRFPLUS's TL/AD drop WRF's `c1h` factor
on this term, so with the hybrid coordinate woof follows WRF's
nonlinear model instead).
The step also runs the simplified physics that WRFDA's TL and AD
models swap in for a forecast's physics (`Window(physics="wrfplus")`,
`woof.grad.wrfplus.physics`). These are WRFPLUS's modified Kessler
(`mp_physics_ad` 99, with `mp_zero_out` 0-2), the surface drag
(`bl_pbl_physics` 98) and DUCU (`cu_physics` 98), with the physics prep,
the tendency update and the heating on every stage. Each scheme
(`mkessler`, `sfcdrag`, `ducu`) matches WRFPLUS 4.7.1's NL, TL and AD
to about 1e-15 in binary64. The step's dot-product and
finite-difference tests pass on CUDA, Metal and the host. This is what
4D-Var's full-physics tutorial lane L0 needs (docs/var.md). On CUDA each
composite call (phy_prep, surface drag and DUCU; moist prep and modified
Kessler) is recorded once per key as a CUDA graph and then replayed
(`woof.grad.wrfplus._tapegraph`). A replay runs the same CuPy kernels on
the same values, so the words are unchanged; the L0 lane's analysis and
CG log are byte-identical to main's, and it runs in about 1,650 s instead
of about 2,540 s on pb's A6000 (back to back on a shared card: 1,655 s
with graphs, 3,008 s without).
`WOOF_WRFPLUS_TAPE_GRAPH=0` turns it off. Metal and the host run the
calls eagerly as before. DUCU and the modified Kessler also have fused
CUDA kernels (`kernels/ducu.cu`, `kernels/mkessler.cu`): one launch for
the base and TL and one for the AD per routine, recorded on the tape as a
single statement (`woof.grad.wrfplus._fused`). Each Kessler column loops
its own sedimentation substeps, so no substep count is read from the card
before a call. They sum in another order than the tape, so their words
differ in the last bits (fused vs tape in binary64: base, TL and AD within
4e-16 of each output's largest value; the user accepted this for the fast
default, 2026-12-17). `WOOF_WRFPLUS_FUSED_PHYSICS` selects the route: unset
(or `auto`) runs the fused kernels on CUDA outside exact mode and the tape
in exact mode, `1` runs the fused kernels in either mode, `0` runs the
tape. The 4D-Var window runs only in exact mode, so L0 keeps the tape's
words by default; with `WOOF_WRFPLUS_FUSED_PHYSICS=1` it runs in about
935 s instead of about 1,340 s on pb's A6000, with the same 40 CG
iterations, a final cost within 7e-18 of the tape's, and an analysis.nc
whose fields are identical at their stored precision. The window
also runs about a convective forecast's full-physics trajectory
(4D.6.A1): Thompson's ice species ride in the TL state as WRFPLUS's
`g_moist` does, with moist `diff_opt` 2 / `km_opt` 4, sixth-order
diffusion (`diff_6th_opt` 1 and 2, `woof.grad.wrfplus.sixth`, WRFPLUS
4.8.1's words, identical in 4.7.1) and `zadvect_implicit` (dropped, as
in WRFPLUS's TL/AD).

### LETKF host solve on every core by default (Linux)

An analysis on host
arrays (no `solve_namespace`, the dense reference route) now runs its
chunks on forked worker processes once the work is large (2x10^8
gridpoint-slot pairs), as the host-staged route already did. Workers are
capped at 64, by the chunk count and by available memory (psutil, bounded
by the cgroup v2 `memory.max`), because each worker holds one chunk's
scratch. The automatic mode forks only on Linux. On macOS an analysis
stays in one process unless `host_workers` or `WOOF_DA_HOST_WORKERS` asks
for workers.
- Every host chunk solve runs with one BLAS thread, so the increments are
the same bytes at any worker count and on any box. Before, a
multi-threaded BLAS made them depend on the core count by up to 1e-14, so
large host analyses change by that much once.
- The trade-off: `host_workers=1`, and mid-size analyses below the
threshold, now solve with single-threaded BLAS. That is slower than a
threaded BLAS but deterministic. Apple's Accelerate is not covered:
threadpoolctl cannot limit it.

### Variational data assimilation (planned; first pieces landing)

[docs/dev/WRFDA-3DVAR-PLAN.md](../dev/WRFDA-3DVAR-PLAN.md) scopes
WRFDA-style 3D-Var on the GPU: WRFDA's own `be.dat` and control-variable
transforms, a conventional-observation 3D-Var checked against compiled
WRFDA 4.7.1, background-error statistics from woof forecasts, and hybrid
3DEnVar with the LETKF members. Radar, GOES and radiances come later;
radiances need an opt-in CRTM. It also scopes opt-in gradient and
neural-network options inside the DA. 4D-Var (outer loops included) is
described below, with its check against compiled WRFDA. So far `woof.da.var` reads WRFDA's `be.dat` and has a
binary64 reference of the control-variable transform `U` and its
adjoint; on WRFDA's tutorial case both equal a compiled WRFDA 4.7.1 word
for word. `DeviceU` runs `U` and `U^T` as CUDA or Metal kernels: the
binary64 oracle tier gives the reference's words, and the binary32
production tier gives the same words on CUDA and Metal under strict
numerics. It also reads OBSPROC's `obs_gts` ASCII the way WRFDA does:
time window, domain check, wind rotation, `q` from `rh`, and the
per-type error rules. On the tutorial case it keeps the same
8,913 of the file's 9,061 reports as WRFDA, in the same order, with the
same grid indices and errors. Reading the tutorial's `ob.ascii` takes about
0.6 s (it took about 5 s): each repeated argument to the correctly rounded
`sin`, `cos`, `exp` and `pow` is evaluated once, and the wind rotation and
the domain check run over arrays, with the same words. The correctly
rounded `exp`, `log`, `pow`, `sin` and `cos` evaluate at 28 digits first
and keep that result where Ziv's test settles it (the 80-digit words,
about 3x faster), which takes 1-3 s off each analysis's innovations. `VarCost` and `minimise_cg` add the cost
function, its gradient and WRFDA's conjugate-gradient minimiser in
WRFDA's operation order, printing WRFDA's iteration log.
It computes WRFDA's innovations, background
check and `Jo` for the surface, sounding, aircraft, wind-profile, AMV,
scatterometer, GNSS precipitable water, GNSS-RO refractivity and satem
thickness types, with the same accepted observations as WRFDA and its
initial cost `J_0` on the tutorial case, and their linearised operators
and adjoints.
`woof var --be be.dat --obs ob.ascii --first-guess wrfinput_d01 --out
BUNDLE` (experimental) runs the whole 3D-Var and writes a
`wrf-analysis-bundle/1` that `woof run --analysis BUNDLE` starts from
([docs/var.md](../var.md)); `--increment PATH` also writes analysis minus
first guess for a cycle that edits checkpoints. On the tutorial case it takes the same 29
iterations as WRFDA, with every logged cost and gradient within 1e-14
relative, and its analysis rounds to WRFDA's `wrfvar_output` word for word.
`--first-guess` may be any full woof history frame (not one cut down by
`[output] preset = "minimal"`, which drops analysis inputs): frames carry the
vertical-coordinate and base-state words on every route, and a compressed
(NetCDF-4) frame is copied to classic for the bundle. Nested cycles keep
one tree across restart legs: a nest that starts after a leg's stop is
carried dormant (`NOT_STARTED`) and starts in the leg that holds its start
(a start equal to a leg's stop opens in the next leg, from the analysed parent).
The default `reference` tier (NumPy binary64 on the host) does its
vertical balance and EOF transforms as one array operation per level
in WRFDA's summation order, the same words as the per-point loops: on a
98x98x256 domain with SEVIRI radiances its minimisation is about 1.7x
faster on pb (446 s to 263 s, 20 iterations).
Radiance scenes are placed on the grid with a vectorised, correctly
rounded `llxy` (double-double with Ziv's rounding test, the same words):
2.6 M pixels in 26 s instead of 9 minutes.
`--tier oracle` runs on CUDA or Metal with the same words;
`--tier production` (binary32) gives one digest on both. The default
`--tier auto` is the oracle tier on a CUDA device or Metal and the
reference tier otherwise (4D-Var, no device; a hybrid or 4DEnVar on Metal takes the oracle tier, ~5x faster there), printing one line with the reason;
it changes no word (`tests/test_var_tier_auto.py`, a radiance + VarBC
case, on CUDA and Metal) and is ~9x faster on the 98x98x256 case
(minimisation 263 s to 28.5 s on pb). The oracle tier takes the
analysis increment from the device `U` (same words; 11.7 s to 0.1 s there).
The radiance term's TL and AD run on the device for the device tiers'
binary64 arrays (`woof/da/var/radiance_device.py`), the host's operations
and scatter order, so the same words: 50,000 locations x 8 channels x 50
levels, TL 2.6 s to 6.7 ms and AD 2.4 s to 2.6 ms on pb's A6000, 368 to
15 ms and 296 to 9 ms on an M3 Max.
Its serial dot product forms its products on the device and sums them on
the host in index order, the same words several times sooner
(`WOOF_VAR_SERIAL_DOT=device` keeps the one-thread kernel).
`woof var` builds only its own command-line parser, not every door's, so
each analysis starts about a second sooner (1.58 s to 0.33 s on pb). The production
tier's 50-iteration minimisation on a synthetic 200x200x50 case with
~10^5 observations takes 3.1 s on an M3 Max (Metal) and 3.2-4.5 s on a shared
A6000 (targets 20 s and 5 s; the tutorial case: 1.4 s and 2.3 s), with
H' and H'^T on the device as an ordered gather (no atomics).
Hybrid 3DEnVar (experimental; `woof var --ensemble-member ... --je-factor`,
or `woof.da.var.hybrid` from Python) adds WRFDA's: the alpha control variable with its `alpha_corr_scale`
recursive filter and vertical localisation (`alpha_vertloc_opt`), blended
with the static `B` through `je_factor`/`jb_factor`, from WRFDA `ep` files
or ensemble members already on the device. On the tutorial case with ten
members it follows a compiled WRFDA 4.7.1 hybrid run's 50 iterations to
3.5e-14 relative; the oracle tier gives the reference's words on the
device and the production tier one digest under fast and strict numerics.
The `woof var` door makes the perturbations from members' history files
as WRFDA's `gen_be_ep2` does (to 2.8e-13 K in `t`; the rest word for
word). Its analysis matches WRFDA's `wrfvar_output` to O7's tolerances:
max |difference| at most 4.7e-5 of the RMS.
`woof.da.var.pairing` (Python API) pairs it with an LETKF cycle: the hybrid's
ensemble is the LETKF's forecast ensemble, and the LETKF's analysis members
are recentred on the variational analysis. Tested on synthetic grids only;
no cycling skill claim, and writing the members back is the controller's.
FGAT (experimental; `woof var --fgat-obs obNN.ascii --fgat-first-guess fgNN`
per time slot) compares each observation with the first guess at its
slot's time, as WRFDA's `num_fgat_time` does. On a 7-slot 12-18Z case
with first guesses from a WRF 4.8.1 (or 4.7.1) forecast, it takes WRFDA
4.8.1 (4.7.1) FGAT's 31 iterations to its final cost, and the analysis
meets O7's tolerances. With an ensemble it runs WRFDA's FGAT hybrid, and with
`--4denvar` 4DEnVar (one ensemble per slot, `--fgat-ep-dir` or members),
which follows a compiled WRFDA 4.8.1 4DEnVar run's 50 iterations to
1.9e-13 and its alpha fields to 1.1e-13; 4DEnVar runs on every tier,
CUDA and Metal.
FGAT and 4D-Var take satellite radiances per time slot
(`--fgat-radiance-scene`), binned, thinned and quality-controlled per
slot with one VarBC over the window, as WRFDA does. On a synthetic
SEVIRI-like scene, FGAT matches WRFDA 4.8.1's (and 4.7.1's) per-slot innovations and
QC, and its initial and final cost to 2e-15 (the CRTM is replayed from
WRFDA's dump). With an ensemble, the FGAT hybrid and 4DEnVar (each slot's
pixels on that slot's increment) take the radiances too, and they match
WRFDA 4.8.1's and 4.7.1's 51 log lines to 3e-13. 4D-Var with radiances
takes `jcdfi` and outer loops (VarBC updated after each loop, as WRFDA's `da_varbc_update` does).
4D-Var (experimental; `woof var --4dvar --boundary wrfbdy_d01 --namelist
namelist.input` with one obs file per slot runs WRFDA's 4D-Var: woof's own
forecast of the window is the nonlinear model and trajectory, P3a's window
with WRFPLUS physics is the TL/AD, and `--max-ext-its N` runs outer loops;
`--tl identity` keeps FGAT-like use; on Metal the command reruns itself in
a host-backend child, as the window is binary64). WRFDA's outer loops
(`max_ext_its`): each loop reruns the nonlinear model, then
relinearises P3a's window TL/AD about the new run and recomputes every
slot's innovations. `Jb` is measured from the first guess and the
increments accumulate, as in `da_solve`. WRFDA's `var4d_bin` and
`time_step` rules are enforced. `var4d_lbc` puts the boundary at the
window's end into the control (`Jl`) and writes `ana02` and the updated
`wrfbdy_d01` (`da_update_bc`). WRFDA's digital-filter constraint `Jc`
(`jcdfi_use`, `jcdfi_diag`) is supported. `--var4d-multi-interval` (off by
default) runs the window over several boundary intervals, with or without
`var4d_lbc`; WRFDA stops there, so it is checked by adjoint and gradient
tests, not against WRFDA. `--var4d-adaptive-step` (off by default) takes a
namelist with an adaptive time step: the first forecast chooses the steps
and the TL, AD and later loops repeat them, checked the same way. Hybrid 4D-Var (an ensemble
with `--4dvar`, WRFDA's `ensdim_alpha > 0`) carries the hybrid increment
at the window's start through the TL model. WRFDA drops the ensemble
increment from the analysis it writes; woof adds it by default, and
`--var4d-hybrid-increment wrfda` (`Var4D(hybrid_increment="wrfda")`)
writes WRFDA's static-only analysis (with `write_increments` in the
namelist, also WRFDA's mixed boundary tables for the next loop).
`--cloud-cv-options 2|3` (opt-in) adds WRFDA's hydrometeor control variables
(cloud water, rain, ice, snow, graupel; 2: statistics from `be.dat`, 3: fixed)
to 3D-Var, FGAT, 4D-Var (through the window's tangent-linear physics) and their hybrids;
its pseudo-observation tests match WRFDA 4.8.1's cost and gradient to 1e-12.
Of the real observations, radar reads them (below).
`--alpha-hydrometeors` (opt-in, with the option above) adds the ensemble members' hydrometeors to the hybrid
3DEnVar and 4DEnVar, so any observation can change them; the analyses match WRFDA 4.8.1's. Hybrid 4D-Var takes them
too: against WRFDA its starting and final costs agree to 0.04%.
Multi-incremental 4D-Var (`--multi-inc 1|2`) runs the innovations at
full resolution and the minimisation on a thinned grid (docs/var.md),
with `--var4d-lbc`, the hybrid and lightning too.
On a dry OSSE, two outer loops lower
the nonlinear cost and pass the gradient, dot-product and TL-vs-FD
checks. The window model perturbs the lateral boundary tables as WRFDA
does with `var4d_lbc` off, and carries each loop's table increment to
the next. Against compiled WRFDA 4.8.1 + WRFPLUS 4.8.1 (and 4.7.1) on
the adiabatic L1 lane it agrees to tolerance, not word for word, because woof runs its
own trajectory (docs/var.md). The window model is binary64 and refused
on Metal. With a CUDA device each slot's conventional `H'`
and `H'^T` run on the device in binary64, with the host stencil's words
(`WOOF_VAR4D_OBS=host` keeps them on the host, as does the host rerun on Metal); on the L1 lane that
removes the ~9 s host scatter.
The 4D-Var window (`--tl window`) also runs in the default (fast) mode:
the forecast's states are re-expressed in the window's strict storage,
and on CUDA the L0 simplified physics take the fused kernels. Fast mode's
starting cost is within 3.5e-3 of WRFDA 4.8.1's on the L0 lane (exact
mode: 6e-4); parity gates stay in exact mode, whose words are unchanged.
Radiance scenes of one sensor with different bands share one VarBC channel
layout (the missing band is rejected by QC); agreeing scenes are untouched.
WRFDA's lightning assimilation (experimental; `woof var --lightning-obs
ob.lightning`, or `--fgat-lightning-obs` per slot for FGAT and 4D-Var):
flash rates as `w`, divergence and `qv` pseudo-observations, ported from
WRFDA 4.8.1. `woof var-lightning-obs` writes WRFDA's file from MTG LI
flashes or a flash CSV; the flash rate unit is per product (MTG LI and GLM:
Fierro's 9 km2 per 10 min; `--unit-product wrfda`: WRFDA's 81 km2 per 30 min), and a
table with no product and no stated unit is refused. WRFDA evaluates the humidity operator's
Magnus factor on kelvin instead of Celsius; woof corrects it by default. On a synthetic case exact mode matches compiled WRFDA
4.8.1 in 3D-Var and FGAT to 1e-14 or better in the cost; for FGAT the
oracle needs a patch, because WRFDA cannot read lightning per slot.
WRFDA's radar radial velocity (experimental; `woof var --radar-obs ob.radar`, or
`--fgat-radar-obs` per slot): WRFDA's file, operator and QC for 3D-Var,
FGAT, the hybrid 3DEnVar, 4DEnVar, 4D-Var and hybrid 4D-Var, ported from WRFDA 4.8.1. `--radar-use rv,rhv` adds rain, snow and
graupel retrieved from reflectivity, `rqv` humidity in cloud, and `--radar-null-echo` removes rain
the radar does not see. `woof var-radar-obs` writes WRFDA's file from woof's radar grid
file and NOAA's MRMS 3-D reflectivity. In exact mode the analysis matches compiled WRFDA to 1e-12 in the
cost on a synthetic case and on WRFDA's own radar tutorial; in 4D-Var, where woof's own forecast supplies the
window, the starting and final costs agree to 0.04%.
`woof.da.var.gen_be` (experimental, Python API, host binary64) makes a
`be.dat` from woof or WRF history files (NMC 24 h minus 12 h pairs, or
ensemble members minus their mean): WRFDA's gen_be stages for
`cv_options` 5 and 7 with `bin_type` 5 only. On WRFDA's own gen_be sample
forecasts it reproduces WRFDA 4.7.1's gen_be to 1e-7 relative (cv5; the
residual is WRFDA's `pi = 3.1415926` sine-transform tables in psi and chi)
and to 3e-12 for cv7, and WRFDA's 3D-Var runs the woof-made file as its own.
Hex meshes (experimental, Python API, first piece): `woof.hex.var` ports
MPAS-JEDI 4.0.1's `Control2Analysis` (psi/chi, pseudo-RH) and `add_incr`
analysis update with their adjoints, and writes the analysis bundle's
`increment.nc`. On x1.2562 it matches MPAS-JEDI's Dirac responses and
analysis to 2e-14 or better. It also has the observation side: OOPS's
barycentric interpolation, GeoVaLs, an IODA reader and UFO's VertInterp,
GnssroRefNCEP, SfcCorrected and Identity operators, whose H(x) is
MPAS-JEDI's word for word on Linux. WRFDA's own innovation/QC and
operators also run on hex columns (`wrfda_columns`; a hex column copied
from a WRF column gives the WRF route's words). `woof hex var` runs hex
3D-Var from a YAML file with OOPS's DRPCG. B is WOOF-RDA's GPU covariance,
or SABER's BUMP NICAS, StdDev and vertical balance read from BUMP's files.
The BUMP readers are an opt-in (`WOOF_ENABLE_BUMP=1`), because BUMP's
sources are CeCILL-C. WOOF-RDA's B is normalised to a unit-diagonal
correlation by default since 2026-12-17, so its `stddev` is the error standard
deviation. Before that, increments came out at about a tenth of it;
`normalise: false` restores the old B. RDA's 240 km synoptic block is an
opt-in. `cost type: 3dfgat|4dfgat` (opt-in, with `tstep`, `slot backgrounds` and
MPAS-JEDI's `MPASstatic` B) runs hex FGAT from the same door. The door writes the analysis, each loop's increment
and, optionally, an analysis bundle. On MPAS-JEDI's `3dvar_bumpcov` lane
(conventional and GNSS-RO) it matches every J to 1e-15
and the analysis to 2e-15. UFO's QC filters (Background, Bounds,
Difference, Domain and BlackList checks, PreQC, Perform Action and NCEP's
GNSS-RO error, plus GFS's AMV checks) run on hex obs spaces when the YAML
lists `obs filters`: with them MPAS-JEDI's QC flags and errors match word
for word and the increments to 1e-10. Huber VarQC (`varqc`) is an opt-in.
With `--iau-window S` the bundle also
carries the increment, so `woof hex forecast --analysis` brings it in by IAU;
an `mpasout` background then needs its init-form twin (`--iau-background`),
which `woof.hex.var.initform` writes from the forecast's history frame and
init. Zero observations give a zero increment.
`woof hex var-cycle` cycles the 3D-Var with the hex forecast: forecast leg, 3D-Var
on the leg's JEDI background, bundle, next leg. It has two routes: MPAS's DA-cycling
restart from the run's own checkpoints, and cold-start legs that bring the increment
in by IAU. With zero observations the restart route continues the free forecast
word for word.
`woof hex var-osse` draws seeded synthetic sondes, aircraft and surface reports
from a hex nature run (random locations, no site data) and scores cycled and free
runs against them (O-B, O-A and the error against the nature run). Its files are in
IODA's own types, so MPAS-JEDI reads them too: on a hex forecast background,
MPAS-JEDI 4.0.1 and `woof hex var` agree on J(0) to 5.5e-10, and their increments
correlate at 1.000000000000 (the J-hex lane, `tools/mpasjedi_oracle/dump_h5c.sh`).
A 5-day, 6-hourly 60 km global OSSE cycle with the production hybrid B (RdaB plus
`RdaEnsembleB`) is stable, and its error against the nature run is below the free run's:
day-5 theta error 1.72 K against 2.32 K, zonal wind 2.38 m/s against 3.93 m/s.
Hex 3D-Var has an opt-in `RdaSurface` obs operator (`woof.hex.var.rda_surface`): WOOF-RDA's
global surface operator on the lowest model level, with its elevation, 2 m and 10 m
transfer factors and gross check. With the observations at cell centres it matches RDA's
own operator to 1e-12 (hex interpolates GeoVaLs barycentrically, RDA by nearest cells).
MPAS-JEDI's 3D-FGAT and 4DFGAT (`woof.hex.var.fgat`, opt-in, Python API)
compare each observation with the background trajectory at its own time; on
MPAS-JEDI's `3dfgat` and `4dfgat` ctests they match every J to 1e-10 and the
increments to 2e-14.
Hex 3DEnVar (`woof.hex.var.ensemble`, opt-in, Python API) takes an ensemble
B: OOPS's localised ensemble covariance with BUMP NICAS localisation (behind
the `bump` opt-in), which matches MPAS-JEDI's `3denvar_bumploc` ctest's J to
4e-16 and its increments to 1e-13; or, for production, WOOF-RDA's
`HybridEnsembleB` (Gaspari-Cohn localisation), applied through CuPy on CUDA or
Metal in float32. On Metal the facade still does its matmul on the host.
Hex 4DEnVar (`woof.hex.var.envar`, opt-in, Python API) adds a time-slot axis
to both ensemble Bs, with per-slot backgrounds, increments and analyses; it
matches MPAS-JEDI's `4denvar_bumploc` ctest's J to 2e-15 and its increments to
4e-14. `woof hex var` takes both, and hybrids of them, in MPAS-JEDI's YAML shapes
(opt-in: `covariance: {kind: ensemble|rda ensemble|hybrid|rda hybrid}`, and
`cost type: 4denvar` with `subwindow`); on the four H7 lanes the CLI equals the
Python API word for word. Without those keys nothing changes.
Hex 4D-Var's observation term (`woof.hex.var.fourd`, opt-in, Python API) takes H'
at every time slot through a pluggable tangent-linear model. With the identity model
it is the 4DFGAT term above; MPAS-JEDI has no tangent-linear MPAS, so any other model
is gated by dot products only.
Hex var's exact mode runs UFO's linear `VertInterp` with a GeoVaL scaling field (scaled 10 m winds), its early
read of the factor included, to MPAS-JEDI's costs; `10 m winds: {roughness: ...}` (opt-in) gives a background
without `u10`/`v10` neutral ones.

Hex var's full linear form (`woof.hex.var.fulltl`, opt-in `linearisation: full`): the minimisation uses
the derivative of the nonlinear H(add_incr(x, dx)) about each observation's own slot, not UFO's held
linear operators. No MPAS-JEDI counterpart; finite differences and dot products are its gates.
Hex var's VarQC families (`woof.hex.var.filters`, opt-in `varqc:` on an obs space, exactly one family): `huber: delta`
(as before), `andersson_jarvinen: {gross_error_probability: A, half_width: D}` (Gaussian plus flat mixture,
Andersson and Jarvinen 1999; A = 0 is the Gaussian Jo) and `student_t: {nu: nu}` (core curvature (nu + 1) / nu, so Gaussian only as nu goes to infinity). Each reweights the error
sigma / sqrt(w) every outer loop (IRLS, w floored at 1e-30) so the quadratic term has the robust norm's gradient,
and the printed Jo is the robust norm. Without `varqc` nothing changes.
Hex var's Desroziers diagnostics (`woof.hex.var.desroziers`, opt-in, Python API, host numpy): `classic` gives
`<(O-A)(O-B)>` and `<(A-B)(O-B)>` against the specified R and H B H^T per obs space and variable (finer by channel,
station or any `MetaData` variable; a missing key is refused by name), `randomised` the perturbed-observation trace,
expected and actual Jo and error factor per group and in total, and `run_randomised` runs the second 3D-Var with
the perturbed observations. The formulas are the WRFDA route's (`woof.da.var.desroziers`).
Hex 4D-Var's window model (`woof.hex.var.window`, opt-in, Python API, CUDA, global meshes): the dry dynamical core
over the time slots with its compiled binary64 tangent linear and adjoint, for the observation term above. No physics
or horizontal mixing in the window and no external oracle; dot products and finite differences are its gates.
Hex 4D-Var (`woof.hex.var.window`, `woof.hex.var.var4d`, opt-in `cost type: 4dvar`, CUDA, global meshes):
strong-constraint incremental 4D-Var through the dry dynamical core and its compiled binary64 adjoint. No physics
or horizontal mixing in the window and no external oracle; dot products, gradient checks and an identical twin are its gates.
Its adjoint keeps each step's tape on the card up to half of the free memory (at least 4 GiB; `HEX_AD_TAPE_VRAM_GB` sets it)
and sends the rest to the host and back.

Hex hybrid B (`woof.hex.var.hybrid`, opt-in, Python API) weights a static and
an ensemble B (OOPS `HybridCovariance`; static duplicated in time for
4DEnVar), matching MPAS-JEDI's `3dhybrid` and `4dhybrid` ctests' J to 2e-15
and increments to 7e-14; the production hybrid is WOOF-RDA's static B plus
`RdaEnsembleB`. `woof hex var` refuses a `kind: rda` covariance (alone or as
`rda hybrid`'s static part) unless `stddev` covers every analysed variable;
it no longer takes 1.0 for the missing ones.
Section 11 plans geostationary imager
radiances for initial conditions: Google's SatWeave mosaic and the native
GOES ABI, Himawari AHI and Meteosat imagers, through an opt-in CRTM into
the LETKF first and into 3D-Var later. Default runs are not changed.

### Lightning and IR cloud analysis for storm-resolving cycles (experimental)

`woof obs lightning` reads MTG LI L2 flashes (`LI-2-LFL` NetCDF) or a
flash CSV and grids them onto a WRF grid as flashes per 9 km² per 10 min.
`woof.da.lightning` turns the gridded rate into Fierro et al. (2012)
moisture nudging in the 0 to -20 C layer: a `QVAPOR` increment, or the
same target as pseudo-RH soundings written into a WRFDA `ob.ascii` for
`woof var`. `woof.da.satellite_cloud` is a clean-room IR-window cloud
analysis: it clears cloud the imager does not see and adds a cloud-top
layer where it sees a cold top the model lacks, after parallax correction.
`woof.da.tree_increments` writes WRF-named increments onto each member
of a nested tree checkpoint set, which `woof run --analysis` cannot do.
The thresholds are not calibrated and there is no scored case yet. GSI's
lightning-to-reflectivity proxy (`convert_lghtn2ref`, LGPL-3.0) is an
explicit opt-in, `WOOF_ENABLE_GSI_LIGHTNING=1` (`optional/gsi_lightning`,
never in the wheels or the sdist), bitwise against the unchanged GSI
Fortran. It writes `[radar_heating]` windows from flashes, so the radar
latent-heating door heats a forecast from lightning alone. That door now
runs on prepared trees (every domain from its own `<windows>/dNN`), takes
`woof sim --radar-heating-table`, and with `anchor = "restart"` heats each
restart leg of a cycle from its own windows. The flash-to-stroke scale is
fitted from public data, GOES GLM against NCEI's daily NLDN tiles: 0.276
on four 2026 days (`woof.obs.lightning_calibration`; `--scale-from glm`,
off by default)
([docs/lightning-da.md](../lightning-da.md)).

### SatWeave imager reader (opt-in; in progress)

`woof fetch satweave`
subsets and caches Google's SatWeave geostationary mosaic (17 bands at
0.1°, 2016 onward; CC BY 4.0, attribution kept in every provenance
record) over anonymous HTTPS. It reconstructs each pixel's satellite and
view geometry, which SatWeave does not publish, from band availability
and the sectors' sub-satellite longitudes
([docs/satellite-imagers.md](../satellite-imagers.md)). `woof fetch geo`
reads native GOES ABI L1b (GOES-16 to 19) from the `bkr/geo` virtual
Icechunk stores on Source Cooperative, which reference NOAA's own files.
It keeps NOAA's calibration and quality flags and gives the true per-pixel
geometry. The same door reads Himawari-8/9 AHI (`--satellite himawari9`)
from NOAA/STAR's sectorized CMI stores, which hold brightness temperature
and reflectance with no quality flag, and Meteosat SEVIRI (`--satellite msg`,
`rss` or `odegree`) and MTG FCI (`--satellite fci`) from Satpy-calibrated
stores. GK-2A AMI's level-1B infrared channels are read with KMA's own
calibration (`woof.obs.geo_icechunk.read_gk2a_scene`) for WOOF-RDA's
water-vapour term, but the radiance operator refuses them: CRTM v2.4 has
no AMI coefficients. FCI's
(MTG-I1, infrared) come from CRTM v3's package with the opt-in
`python -m woof.rtm.crtm_build --add-fci`, which converts them to the
v2.4.1 binary layout. 3D-Var then assimilates FCI's 6.3 and 7.3 µm
water-vapour channels with SEVIRI's errors and QC (woof's own
`radiance_info` row, since WRFDA has none). `woof.rtm` adds a clear-sky
infrared operator. It uses JCSDA CRTM v2.4+ (CC0). One command,
`python -m woof.rtm.crtm_build --install`, clones it, builds it and
fetches only the imager sensors' coefficients into `~/.woof/crtm`, where
woof finds them with no environment variables. It gives brightness temperatures and Jacobians from woof
columns or from an isobaric analysis. `woof.da.obs_radiance` (opt-in) turns a scene
into LETKF batches. It thins the scene, runs H(x) per member through
CRTM, screens for clear sky, applies a static bias correction and a gross
check, and places each observation at its weighting-function peak.
`woof var --radiance-scene DIR` (opt-in) assimilates clear-sky imager
radiances in 3D-Var. It uses WRFDA's channel selection and errors, its
clear-sky QC, GSI thinning and the CRTM K-matrix, and adds VarBC. The bias
coefficients join the control vector with WRFDA's predictors,
preconditioning and `VARBC.in`/`VARBC.out` files
(plan section 13). The adjoint holds to 1e-13 and the gradient check to
1e-6, and the production-tier words are the same under fast and strict
numerics. The microwave sounder (WIS2) records plug into the same term.
`woof var --rtm-emulator ARTEFACT` (opt-in, experimental; refused in exact
mode) swaps CRTM's clear-sky forward model and K-matrix for a `woof.nn` MLP
(`woof/rtm/emulator.py`, CUDA/Metal/host). The MLP predicts Tb and K
directly, so the TL/AD stay consistent. Columns outside the trained range go
to the real CRTM. A seeded 1 % of columns is re-run through CRTM every cycle
as a spot check, and the bundle's receipt records the artefact's SHA, the
fallback counts and the Tb/K errors. `tools/crtm_emulator.py` generates
training data from woof WRF and hex states, trains, scores and benchmarks.
No artefact or data is in the repository. For GOES-16 ABI channels 8-10
and 14 on GR-V3, the held-out Tb RMSE is at most 0.18 K and the dominant-level
K error at most 5 %. The analysis differs from the CRTM one by 2-5 % of the
increment RMS in u, v, t and psfc, and by 9-11 % in q. The emulator call is
12-18 times faster than CRTM's K-matrix on 50,000 columns (pb). Gates,
speeds and limits are in `docs/var.md` ("CRTM emulator").
`woof.rtm.crtm_allsky` (opt-in, off by default) adds cloudy, all-sky
infrared and visible radiances from CRTM's own CloudCoeff cloud optics.
`python -m woof.rtm.crtm_build --add-cloudcoeff` fetches `CloudCoeff.bin`
from CRTM v2.4.1's package, checks it against a pinned sha256, and
rebuilds an older library so that it has the all-sky shim. The table is
never committed or redistributed. `AllSkyOperator.simulate_allsky` takes
per-species layer water paths, effective radii and cloud fraction
(`woof.rtm.profiles.Clouds`, built from WRF or hex hydrometeors). It
returns all-sky and clear-sky Tb, CRTM's total cloud cover and the
K-matrix, including dBT/d(water path), d(radius) and d(cloud fraction).
The radiative transfer is CRTM on the host. On CUDA or Metal,
`take_columns` gathers the observed columns on the GPU and copies only
those columns, so every backend gives the same words. Microwave cloud
optics are refused. Two CRTM v2.4.1 findings are corrected by default:
CS1, where a cloud fraction in [1e-12, 1e-6] runs the column as fully
overcast, and CS2, where K reports a radius sensitivity beyond the
table's 2-100 µm infrared radii, a range in which the forward model is
flat. Exact mode applies neither correction. In exact mode the forward
and K words equal those of a standalone CRTM driver
(`tools/crtm_allsky_oracle`), with 0 differing. Existing clear-sky
calls and outputs are unchanged.

### WIS2 observation reader (opt-in; in-situ families first)

`woof obs wis2 fetch` reads the WIS2 Global Cache archive
(`bkr/obs/wis2.icechunk` on Source Cooperative, anonymous). It covers
land stations (BUFR and SYNOP TAC), ships and buoys, radiosondes,
aircraft and wind profilers in a time window and box. It applies the
store's quality flags and keeps the latest correction of each report.
It merges each sounding's TEMP parts, and it checks every part against
the rest of its launch. A part whose pressures are ten times too large is
detected and refused; the US Part D (`TEMP_DD`) objects in the store
have this fault. Errors are WRFDA's OBSPROC table (`obserr.txt`). It
writes a `gpuwm-obs.table.v2` table for the LETKF (`--table`) and
OBSPROC's `obs_gts` ASCII for `woof.da.var` (`--obs-gts`). Profilers go
only to `obs_gts`, because the LETKF's point operators are
pressure-level only. The LETKF uses aircraft rows (WIS2, ACARS and
PrepBUFR alike) only with `woof local-da --assimilate-aircraft` (opt-in);
ship rows have no operator yet. WIS2 has no US AMDAR. Satellite point
winds are opt-in families: `--families amv,scat` reads atmospheric
motion vectors (WMO template 310077 only; quality index without forecast
at least 80; geostationary, plus polar AVHRR, MODIS and VIIRS) and ASCAT
10 m winds (the selected ambiguity; land, ice and cell-quality flags
refused), with WRFDA's SATOB and QSCAT errors and an optional
`--thin-km`. AMVs go to both outputs. Scatterometer winds go to
`obs_gts`, and to the table under a label the LETKF has no operator for
yet. WIS2 has no GOES AMVs. `--families ro` reads GNSS-RO refractivity
profiles (template 310026: COSMIC-2, FY-3, PAZ and others relayed by JMA
and CMA; EUMETSAT's products carry bending angles only and are counted,
not used). Each level sits at its tangent point, 0-30 km, with WRFDA's
gpsref error and the observed-gradient (super-refraction) checks of
`da_qc_gpsref`. Profiles go to the table (`ro_refractivity_tangent_point`,
the LETKF's existing refractivity operator) and to `obs_gts` as FM-116.
`woof obs wis2 radiances` reads AMSU-A, MHS and ATMS footprints (Metop-B
and -C, S-NPP, NOAA-20 and -21) to one `.npz` per instrument. Sensors
CRTM has no coefficients for are counted and refused.
`woof.da.obs_mw` (opt-in) turns them into LETKF batches. It uses CRTM
v2.4 clear sky over open sea, WRFDA's channels, errors and screens
(`da_qc_amsua`, `da_qc_mhs`, `da_qc_atms`: scan edges, scattering
index, background cloud, 15 K and 3 sigma), and a static bias
correction. Each channel sits at its Jacobian peak. Metop-B's channel 15
is dead, so its scattering check uses the channel 1-2 cloud liquid
retrieval instead. The 3D-Var radiance term comes later
([plan section 12](../dev/WRFDA-3DVAR-PLAN.md)). In one real case
(GEFS ensemble, Europe and the North Atlantic, 2026-10-28 12Z) the
WIS2 satellite and aircraft families reduce their own O-A, and
MHS and ATMS departures fall on columns that were not assimilated as
well. Against held-out radiosondes the analysis is neutral to slightly
better without AMVs. With AMVs, upper-level winds are 3-4 % worse
(plan 12.8 item 6). The 31-member solve runs on host-staged arrays
(`solve_namespace=np`) with 12 forked workers, 237k active points: the
transform took 65 s, against 20 minutes in one process at 4 members.

### Radar ducting diagnostic

`woof ducting PATH... --out DIR` reads
`wrfout` frames and writes per-frame NetCDF fields of duct type
(surface-based or elevated), base, top and strength from modified
refractivity, plus a CSV of coverage over an optional `--region` polygon
and `--sea-only` mask. Evaporation ducts below the lowest model levels are
not diagnosed.

### Observation referees for MPAS-layout history

These are for the hex
model or native MPAS-A.
- `woof.hex.sonde_profile_referee` scores temperature against radiosondes
  at the mandatory levels, by latitude band and lead, including the drift
  per 24 h. The sondes are IGRA v2 and WIS2, read from the Source
  Cooperative icechunk stores.
- `woof.hex.station_wind_referee` scores the 10 m wind speed against
  WIS2 land SYNOP reports by latitude band and lead, globally.
- `woof.hex.qpe_cell_referee` scores 24 h precipitation against Stage-IV,
  averaged onto the model's cells.
- All three compare two arms with a case-paired bootstrap
  ([obs-referee.md](../../components/hex/docs/obs-referee.md)).

### Irradiance verification against NREL NSRDB

`woof solar nsrdb` reads 10-minute GHI/DNI/DHI and clear-sky series at sites from the public source.coop Icechunk store (anonymous, no download of whole files), and `woof solar score` scores a model series (instant or interval-mean) with bias/MAE/RMSE, correlation, ramps and skill against smart persistence ([solar-products.md](../solar-products.md)). Observations only; the NSRDB 10-minute timestamp convention is inferred, not stated by NREL.

### Satellite precipitation verification: CMORPH CDR

`woof.obs.cmorph` fetches NOAA's CMORPH Climate Data Record (public AWS bucket, 60S-60N; 8 km/30 min, 0.25 deg hourly and daily) through `rw_precip fetch`, decodes and accumulates it into the same precipitation packs IMERG and MRMS use, and remaps it to a model grid. It covers cases with no radar and no IMERG (southern Africa). The record has a latency of months and a documented cold-season low bias; the remap is nearest or cell-average, not area-conservative ([international-obs.md](../international-obs.md#7-satellite-precipitation-the-cmorph-cdr)).

### Snow and ice verification harness

`woof obs snowice {depth,ptype,seaice}` (`woof/obs/snow_ice_verif.py`) scores a forecast field, or an analysis product, against snow and ice observations. It reads and scores only; a forecast is unchanged. The score functions are plain numpy. A forecast field is a WRF, MPAS or lat/lon NetCDF variable, sampled nearest-neighbour.

- `depth`: bias, RMSE and MAE (forecast minus observation) of snow depth against SYNOP `snow_depth`, or of depth or SWE against SNOTEL. `--fc snodas` cross-verifies the SNODAS analysis.
- `ptype`: a 4-class (none, rain, snow, mixed) contingency table against SYNOP `present_weather` (BUFR 020003), with hit rate, false-alarm ratio, frequency bias, CSI, ETS and HSS per class and the multi-category HSS. `--fc mrms` scores the MRMS `precipitation_flag` (CONUS) as the forecast. Types that name no phase (unspecified precipitation, showers, thunderstorms, hail, ww 20-29) are dropped, not scored.
- `seaice`: extent error and the integrated ice-edge error (IIEE, over plus under, km2) at a 15 % threshold against OSI SAF OSI-401 daily concentration on its 10 km grid, with `--fc persistence` as the baseline. Cell area is the nominal 100 km2; the projection scale factor is ignored.

Sources and licences. Nothing is uploaded or mirrored; sources outside `bkr/obs` are read from the provider and cached under `$WOOF_SNOWICE_CACHE` (default `~/.cache/woof/snowice`).

| Source | Where | Licence |
|---|---|---|---|
| SYNOP `snow_depth`, `present_weather` | `bkr/obs/wis2.icechunk`, `land/reports` (anonymous) | WMO WIS2 Global Cache data, WMO Resolution 40 "essential" data: free and unrestricted exchange, no licence text in the store. Redistribution terms are not stated by the store. |
| MRMS `precipitation_flag` | `bkr/mrms/mrms.icechunk` (anonymous) | NOAA NSSL MRMS, US government work (public domain). The store itself carries no licence file. |
| SNOTEL SWE and depth | NRCS AWDB REST service | USDA/NRCS, US government work (public domain); credit NRCS. |
| SNODAS | NSIDC G02158 (`noaadata.apps.nsidc.org`) | NOAA NOHRSC, US government work (public domain); NSIDC asks for the citation doi:10.7265/N5TB14TC. SNODAS assimilates SNOTEL, so a SNODAS-against-SNOTEL score is a decode and grid check, not independent skill. |
| OSI SAF sea-ice concentration OSI-401 | `thredds.met.no` (MET Norway/EUMETSAT) | File metadata says "Free", "Copyright 2026 EUMETSAT". The OSI SAF policy allows free use with attribution (acknowledge "EUMETSAT OSI SAF"); a formal redistribution grant is not stated in the file, so this harness does not redistribute it. |

### Convective cell growth: width, depth and environment (opt-in)

`woof cell-growth {model,score}` (`woof/verify/cell_growth.py`, readers in `cell_growth_io.py`) tracks convective cells in WRF history files and in a radar composite, and regresses each complete track's lifetime-maximum depth on its width plus the near-cloud environment at initiation, after Feng et al. (2026, JGR-A, doi:10.1029/2026JD046369) and Varble et al. (2024, doi:10.1029/2024JD041769). `score` fits the same regression to radar cells on the model grid and reports, model against radar, the width-depth slope (all cells) and the mid-level RH slope of narrow cells, with difference, ratio and z. It reads and scores only; nothing in a forecast changes.

- Cells: 4-connected composite reflectivity >= 30 dBZ, >= 2 pixels. Width: area-equivalent diameter of the cell, or (model) of the w >= 1 m/s points at the most-unstable parcel's LCL height inside the cell. Depth: 10 dBZ echo-top height (or, model, cloud top minus LCL). Environment: the mean profile over clear points 5-20 km beyond the cell's equivalent radius from its centroid; MUCAPE (as sqrt(2 CAPE)), RH at 5 km ASL, 0-6 km bulk wind difference. Narrow < 12 km, wide > 16 km. Tracks that split off, merge, touch the edge or run past either end of the series are excluded. Every threshold is a field of `CellGrowthConfig`.
- Radar: `--radar {mrms,opera,norway}` reads `bkr/mrms/mrms.icechunk` (rain rate, Z = 200 R^1.6), `bkr/precipradar/opera_dbz.icechunk` or `norway_radar.icechunk` anonymously and averages in linear Z onto the model grid; `--radar-npz` takes a composite already on the grid. Radar environment comes from the run itself.
- Limitation: the `bkr` stores hold 2-D composites only, with no volume or echo-top product, so radar depth needs `--radar-eth` (echo tops on the model grid); without it the scores refuse. The ESSOAr preprint and the paper's full text were not retrievable: the definitions follow the abstract and Varble et al. (2024). Both papers are CC BY-NC-ND; no text or code from them, or from PyFLEXTRKR, is used.

- Correctly rounded atan2f: the hex variational `WindDirAngleDiff` filter takes the binary32 angle correctly rounded (`woof/core/atan2f_cr.py`: binary64 `atan2` rounded once, decimal evaluation within 4 binary64 ulps of a rounding midpoint), so its words no longer change with the host libm or NumPy loop. NumPy's float32 `arctan2` differed from it by 1 ulp on 2.2% of random wind pairs (0 after). Exact mode keeps the host's `arctan2`. Host code, so CUDA, Metal and CPU runs agree.

## Ensembles and machine learning

### Adaptive ensemble member count (opt-in)

An `[ensemble.adaptive]`
table plans `members` (N_max) and runs them in waves. After each wave a
stop rule fixed before the run is checked on the members' product
diagnostics: the standard error of an exceedance probability, and/or the
change in ensemble mean or spread of named fields. Once the rule holds,
no further wave starts. Seeded members are a prefix-valid roster, so the
products for N_used members are byte-identical to a plain N_used-member
ensemble with the same seed (with deterministic members). Waves are
barriers, so a multi-card run gives up some card refill. Rosters of
distinct sources or named arms are refused. `ensemble-run.json` records
N_max, N_used, the rule and every check
([docs/public/ENSEMBLE.md](ENSEMBLE.md)).

### Calibrated ensemble products (opt-in)

An `[ensemble.calibration]` table writes calibrated companions beside the
raw ensemble products, so a run can use fewer members and correct the
products statistically. T2, dewpoint and 10 m wind get NGR/EMOS,
N(a + b·mean, c + d·spread²), truncated at zero for wind. The parameters
come from the config or a CRPS fit (`python -m woof.ensemble.calibration
fit`); without either, the default is a finite-ensemble inflation
d = 1 + 1/N. Precipitation gets a neighbourhood probability (NMEP or NEP)
computed from the paintball member bits. The raw products stay
byte-identical, and `ensemble-run.json` records the method and parameters.
`maps = true` (off by default) also draws the calibrated products, quantile
maps included. `u10` and `v10` may be added to `fields`: the run then writes
their raw mean and spread and calibrates each with an untruncated normal
(the marginal form of the bivariate EMOS of Schuhen et al. 2012).
`python -m woof.ensemble.calibration archive` builds the training pairs for
`fit` from finished product trees and the WIS2 archive's station reports.
`[ensemble] branch_at_hours` on a domain that streams or splits is refused
before the control runs.
`python -m woof.ensemble.calibration apply` also runs it on any finished
product tree, including hex trees
([docs/public/ENSEMBLE.md](ENSEMBLE.md#calibrated-products-opt-in)).

### Neural-network column physics (opt-in, inference only; in progress)

`woof.nn` loads a column model (a manifest with weights hash, units,
normalisation and trained input range) and runs it with PyTorch on CUDA
(DLPack, no copies; `recast-woof[nn-torch]`, never a base dependency) or
MLX on Metal (PyTorch artefacts also run there, on torch-MPS). A safety layer refuses, clips or falls back to the physics
scheme outside the trained range, and limits outputs, keeps moisture
positive and can fix column budgets. `woof run`/`woof go --nn NN.toml`
with `mode = "tap"` records a WRF-route scheme's column inputs and
physical-rate tendencies to Zarr or Icechunk as training data, leaving the
forecast byte-identical. `mode = "residual"` or `"replace"` applies a
model at the same seat through the couplers' own path, with a fallback to
the scheme outside the trained range. Such runs are not WRF-identical:
`GPUWM_WRF_EXACT=1` refuses them, and checkpoints bind the artefact.
`python -m woof.nn.train TAP OUT` trains a small MLP on a tap with NumPy
alone, and `tools/nn_seat_cost.py` measures the seat's per-step cost; a
worked 24 h, 9 km example (PBL emulator, CUDA and Metal) is in
[docs/nn-physics.md](../nn-physics.md). `woof hex forecast --nn`
puts the same seat on the hex MPAS route. It taps or adjusts the held
physics source (`scheme = "total"`, theta and moisture rates) before
SPPT, IAU and nudging. The tap uses interior cells only, an applying
model skips the specified zone, and the hex carrier binds the artefact.
`woof.nn.hex_backend` is an example `woof.hex.rows` backend that adds a
model to a column batch.
On hex, 5-day emulator runs on a uniform and a variable-resolution mesh
were stable on CUDA (the uniform one also on Metal) and kept the mass
budget. Trained on six cycles over four seasons (P2.6), the model
passes the plan's G2 gate. T2 is not worse than the physics run at 95 %
on either mesh, and better on the uniform mesh on CUDA (-0.06 K).
Most column calls (94-97 %) still fell back to the schemes in the
evaluation week, because its stratosphere lay outside the training
range. Training on the lowest 44 levels (P2.7) cuts the fallback to
21 % on a fresh cycle (66 % on the variable mesh, whose `dx` is out of
range), but T2 is then no better than the physics run (+0.04 K, CI
spanning zero): no evidence of skill. Results and per-step costs are in
[docs/nn-physics.md](../nn-physics.md).
`mode = "substitute"` (opt-in, `scheme = "radiation"`) is the one mode
that saves time: the model stands in for the radiation CALL itself, so
the scheme does not run. It covers the WRF route's LW+SW call and the
hex MPAS suite's `rrtmg_sw`/`rrtmg_lw` slots, with one column vocabulary
and an artefact pair (`model_sw`, `model_lw`) for both. The scheme runs
only on a call with out-of-range columns. Refused in exact mode and under
`GPUWM_WRF_EXACT=1`. The receipt names both artefacts, the call and
fallback counts, and the outputs the model does not produce. Training data
come from `tap_target = "call"`: a tap of the radiation call itself, with the
forecast unchanged. `tools/rad_emulator.py` trains a pair, scores it against
gates fixed before training, measures forecast drift and checks every runner.
Two pairs are in the repository, not the wheel, and pass every held-out
gate and every drift gate: the hex RRTMG pair (`woof/nn/artefacts/rrtmg-hex-l55`)
and the WRF legacy-RRTMG pair for the 49-level eta set
(`woof/nn/artefacts/rrtmg-wrf-l49`, `o3input = 2`). The WRF pair reads the CAM
ozone climatology the scheme uses (`o3`, made by the seat at each call) and its
longwave is a 2-seed mean. The WRF radiation stage runs 1.3x faster on CUDA
and 3.1x on Metal. RRTMGP and RRFS-suite radiation are not covered
([docs/nn-physics.md](../nn-physics.md)).

### Branched surface-state ensembles (opt-in)

`[ensemble]
branch_at_hours = h` runs member 0, the control, unperturbed from the
start. The other members restore its checkpoint at hour h, apply their
seeded surface perturbation there and run to the end, so they cost
(T-h)/T of a full member. Before h there is no spread, and ensemble
statistics for those hours are suppressed. After h the ensemble is
under-dispersive while the perturbations grow. Shared-source
surface-state ensembles only, on one domain or on a tree of nests that are
fixed and present from the initial time
([docs/ensemble-prepared-execution.md](../ensemble-prepared-execution.md#branched-members-branch_at_hours-opt-in)).

Branch keys. A branched child's seed is a pure function of where it
branches from: `woof.ensemble.seeds.branch_key(parent_label, branch_time,
child_index, kind)` hashes `"{parent_label}|{branch_time}|{child_index}|{kind}"`
with SHA-256; the key label is the first 16 hex characters and the seed the
first 8 bytes, big-endian. A numeric branch time is written `.17g`. On a
label collision the index becomes `"{idx}#{c}"`. `branch_lineage(..., key=)`
records the key in the lineage row's branch, and `replay_branch_key` checks
that a recorded key still replays from its own fields, so any clone can be
rerun on its own. Nothing in the default numerics changes.

`branch_at_hours` also takes a list with `branch_fanout` (a branch tree,
`woof.ensemble.branch_tree`): `branch_at_hours = [0.5, 1.0]`, `branch_fanout
= [3, 2]`, `members = 6`. At each time every member alive spawns K-1
children from its checkpoint; each child restores its parent's checkpoint,
takes its seeded surface perturbation there and, like any member, keeps the
checkpoints of the later times. Members run parents first. Frames up to the
last branch time that not every member filled are suppressed (the same
reason as for one time), and the run receipt carries the tree, each time's
parent checkpoints and the member masses by epoch (w_parent/K inherited).

### Branched hex ensembles (opt-in)

`woof hex global --members N --branch-at-hours H` runs member 0, the
control, unperturbed to the end and writes its checkpoint at hour H. The
other N-1 members restore that checkpoint, take their own seeded
perturbation and run from H to the end, for C + (N-1) C (T-H)/T instead of
N C. All members share one start, so `--members` is a count of at least 2
(a roster, a source with members, `--lagged` and `--member` are refused).
MPAS suite route (`--physics-row mpas`) on one card; other routes are
refused by name. Statistics before H are suppressed (the control's own
history holds those hours, as on the WRF route), and the run writes
`branch-ensemble.json`: the control's checkpoint and its sha256, per-child
key, increment and lineage row (`gpuwm-member-provenance.v2`
`branch_lineage` with the branch key), the frame weights before and after H
and the cost fraction.

`woof hex regional --members N --branch-at-hours H` does the same for a
region: only the control (the start row itself) is prepared; N-1 more rows
share its start and boundaries, are registered in `ensemble.json` as `b001`,
`b002`, ... and restore its checkpoint. A source with members and `--lagged`
are refused; a lost member is not retried alone (it needs the control).

Branch trees: `--branch-at-hours 3,6 --branch-fanout 3,2 --members 6`
branches again at each later hour. At each time every member alive spawns
K-1 children (K descendants each, itself included), each carrying 1/K of its
parent's weight (`woof.ensemble.branch_tree`); `--members` is the product of
the fan-outs. Members run in waves (the control with a checkpoint at every
branch time, then the members spawned at the first time from their parents'
checkpoints, and so on), each child's lineage row nests its parent's, and its
key hashes the parent's label. `branch-ensemble.json` carries one weight
receipt per epoch (`epochs`): before the first time only the control is
present and the statistics are suppressed, then each epoch's present members
with their inherited masses, and the cost fraction of the whole tree. The
WRF route's `[ensemble] branch_at_hours` takes one time; the tree is hex-only
for now.

`--branch-perturbation reseed` (default) gives each child new
stochastic-physics keys from H; the pattern state at H is the control's, so
the child equals a fresh run from H with its key. `random-field` adds a smooth
Gaussian increment (correlation `--branch-length-km`, default 500) of theta
(K) and qv (fraction), amplitude per variable in `--branch-amplitude`
(default `theta=0.3`), vertically tapered to zero at the ground and the lid;
the children keep the control's stochastic keys, so zero amplitude gives the
control's words. Branching off one control is under-dispersive (spread-skill
about 0.6): the door says so, and `--branch-inflation F` scales a random-field
increment. Default runs are unchanged.

### Member-weighted ensemble scores

`woof.ensemble.weighted_scores` scores an ensemble with unequal member
masses: CRPS (plain, and fair with the pair term divided by 1 - sum w^2),
the randomized PIT u = sum_{x<y} w + V sum_{x=y} w, the
reliability-weighted spread sum w (x - m)^2 / (1 - sum w^2) and the
spread-skill factor sqrt(1 + 1/N_eff). The hex
`components/hex/tools/ensemble_spread_skill.py` and
`tools/earth2_da_spread_skill.py` take `--weights NAME=MASS,...`: given
masses are used by default (no second switch), and the hex tool then also
reports a PIT histogram per field and region. No weights, or equal masses,
run the unweighted arithmetic, so those words are unchanged. The Rust
`woof verify-ensemble` scorer is unweighted.

### ML ensemble members (opt-in)

Members of Earth-2 ML global ensembles (FCN3, AIFS-ENS and the other
generated rows) drive the start and boundaries of regional physics
members, next to GEFS- or GFS-driven ones. On WRF through `[ensemble]
trajectories` and `woof earth2 --mix`; on hex through
`woof hex regional --members n0333-n0334,earth2-aifs-ens:n0333,gfs`, with
one ML job per model and cycle, precomputed batches (`--earth2-input`, so
Metal can run from a batch made on a CUDA card) and the noise ids WRF
uses (hex member k is WRF `n<333+k>`). Weights under CC BY 4.0 (the AIFS
rows, GenCast-mini, WeatherNext 2) or the NVIDIA Open Model License
(Atlas) run by default with attribution, which the rows, the ensemble
record, the product receipt and the WRF run receipts carry; other
restricted weights need `--accept-licence`. ML members start from their
model's own analysis, as on WRF: IFS for the AIFS rows, ERA5 for the
others (`--earth2-ic-source` on hex, `--ic-source` on `woof earth2`,
`--earth2-ic-source` on `woof fetch` choose another). Mixed rosters are
weighed by member count and labelled uncalibrated. One that names no
physics runs every member on the GFS ensemble's physics
(`convection_permitting`, `hrrr-like-aerosol`) and logs it. AIFS-ENS does
not fit a 48 GB card, so there it comes from batches made elsewhere
([docs/public/EARTH2.md](EARTH2.md#ml-members-in-a-hex-regional-ensemble)).

### Earth-2 models on Earth2Studio 1.0

The managed Earth2Studio environment behind `woof earth2` and the
`earth2-*` sources is pinned to 1.0.0 (it was 0.19.0). Forced models
(StormCast) run through `PrognosticRunner`, and a member rerun alone
replays its ensemble run. woof writes the frames in the NetCDF layout
its profiles read, because 1.x's own backend changed the time encoding.
Member noise follows the 1.x random-number stream, so forecasts differ
from 0.19 runs by about the member spread. Batched FCN3 members share
their noise evolution after the first step, as they did under 0.19
([docs/public/EARTH2.md](EARTH2.md)).

### HealDA v2 observation-only analysis (opt-in source)

`earth2-healda-v2` runs NVIDIA's HealDA v2 in the managed Earth2Studio
1.0 environment. It builds a global 0.25° analysis at the cycle from NNJA
observations in the window from 45 h before to 3 h after the cycle:
conventional, GPS-RO, satellite winds and microwave/infrared radiances.
It uses no background forecast. The row is an analysis only. It takes
`--hours 0`, refuses any forecast lead, and writes one lead-0 frame in
the `earth2-pl13-q-netcdf-v1` layout the other Earth-2 rows use, so WRF
and hex read it as an initial state. The lateral boundaries come from
another source. It needs a CUDA 13 driver and about 40 GiB of free GPU
memory. Weights are OpenMDW-1.1 and the code is Apache-2.0. No default
changes: the analysis is used only when the source is named
([docs/public/EARTH2.md](EARTH2.md#healda-v2-observation-only-analysis)).
On a Mac the analysis runs natively on the Metal GPU through torch MPS,
with the pure-torch kernel forms below; no TransformerEngine, cuDF or CuPy.
Against the upstream CUDA analysis of 2026-01-15T00, per-channel rmse/std
was 2.4e-3 median and 1.6e-2 at most (tolerance 2.5e-2), in 949 s using
about 75 GiB of Metal memory. Reusing an analysis made on a CUDA host,
copied with its fetch directory, remains the fallback
([docs/public/EARTH2.md](EARTH2.md#on-metal-or-another-host-without-cuda-13)).

`woof/healda_torch.py` holds pure-torch forms of HealDA's CUDA-only
kernels: the ragged pixel cross-attention (Triton), the disk spatial
attention (compiled `flex_attention`), observation featurization (Triton)
and the fused FiLM MLP. `install(device)` patches the pinned HealDA
revision so it imports and runs without Triton on any torch device. It
changes nothing on CUDA unless asked (`kernels="torch"`).
`tools/healda_kernel_parity.py` compares each form with the CUDA kernel on
a card, using the checkpoint's own layers. On an RTX A6000 the largest
relative differences were:

- pixel attention 3.4e-3, over 20 M tokens (tolerance 1e-2). Its error
  against a float64 reference equals the Triton kernel's (4.2e-3).
- disk attention 4.9e-3 at level 6 with 8 frames (tolerance 2e-2), with
  0 mask mismatches in 36 M pairs.
- featurize: identical ids, and metadata within one bf16 ulp.
- FiLM tokenizer 5.6e-3.

### WIS2 observations for HealDA v2 and the other Earth2Studio DA models (opt-in)

`woof fetch --source earth2-healda-v2 --earth2-obs MODE` chooses what the
analysis assimilates. The default, `nnja`, is NNJA alone, as before.

- `wis2` takes the conventional, GPS-RO, AMV, AMSU-A, IASI and CrIS
  streams from the WIS2 Global Cache archive (`bkr/obs/wis2.icechunk`).
  It takes ATMS, AMSU-B, MHS and AIRS from NNJA.
- `nnja+wis2` takes NNJA plus each WIS2 report NNJA lacks.
- `wis2-only` takes WIS2 alone.

`woof/obs/wis2_e2s.py` reads the window with `woof.obs.wis2`'s quality
control and lays the reports out as Earth2Studio's NNJA sources do. It
writes three wide frames: `prepbufr` (PrepBUFR report types 120/220,
131/231, 180/280, 181/281, 183/284, 229 and 290, with NNJA's columns and
quality mark 2), `gpsro` (the ionosphere-corrected bending angle at each
tangent point) and `satwnd` (AMVs with the NCEP dump subset HealDA types
them from). Each row also carries its WRFDA OBSPROC error. HealDA does not
read the error.

`woof obs wis2 e2s --init T --out DIR` writes the frames as Parquet with a
receipt. The receipt records the store snapshot, the window and every QC
count. `--streams` names the frames to write (default `prepbufr gpsro
satwnd`). `surface` is a long `t2m`/`d2m`/`u10m`/`v10m`/`msl`/`sp` frame in
the layout the surface DA models (StormCast SDA, CorrDiff SDA) read. Write
all four with `--streams prepbufr gpsro satwnd surface`. The fetch receipt records the observation source and the rows each
source gave per stream. A fetch is reused only under the same source.

In `nnja+wis2` a WIS2 report is dropped as a duplicate when NNJA holds the
same report. The keys are:

- surface reports: station and hour;
- soundings: station and cycle;
- other reports: position, minute and pressure;
- occultations: satellite, transmitter and minute;
- AMVs: satellite, NCEP subset and hour. A WIS2 or direct wind is dropped
  when NNJA holds any wind of that satellite and subset in that hour, so
  two producers' winds from one image (JMA and NESDIS Himawari, EUMETSAT
  and NESDIS Metop) are not both assimilated.

`woof/obs/e2s_obs_merge.py` does this inside the Earth2Studio runtime,
which loads it by path. `land_reports(..., extras=True)` also carries snow
depth, present weather, visibility, gust and precipitation totals, which
the reader dropped before.

HealDA v2 on pb (A6000), cycle 2026-11-05T00, window -45 to +3 h,
snapshot `R24W7D2KCQAGK7V1QC3G`:

- WIS2 built 4.50 M PrepBUFR rows, 7.90 M GPS-RO levels and 12.7 M AMVs.
  NNJA has 9.40 M, 19.6 M and 22.4 M.
- In `nnja+wis2`, WIS2 adds rows NNJA lacks:
  - 1.99 M PrepBUFR rows;
  - 2.14 M GPS-RO levels;
  - 10.7 M AMVs, mostly Meteosat-12, which NNJA does not carry.
- Observation-minus-analysis (mean / RMSE), interpolated from the 0.25°
  output. Sondes are within 3 h on the model levels; surface stations are
  within 1 h.

| obs set | `nnja` analysis | `wis2` analysis | `nnja+wis2` analysis |
|---|---|---|---|
| NNJA sonde T (K), n 3 211 | -0.03 / 1.38 | -0.02 / 1.43 | -0.03 / 1.38 |
| NNJA sonde u (m/s), n 7 347 | -0.00 / 4.14 | +0.02 / 4.19 | +0.01 / 4.16 |
| NNJA surface T2m (K), n 24 625 | +0.21 / 1.94 | +0.07 / 1.97 | +0.18 / 1.95 |
| WIS2 sonde T (K), n 7 788 | +0.13 / 2.53 | +0.13 / 2.53 | +0.13 / 2.52 |
| WIS2 sonde u (m/s), n 7 732 | +0.01 / 2.13 | +0.01 / 2.14 | +0.01 / 2.15 |
| WIS2 surface T2m (K), n 28 401 | +0.13 / 2.46 | -0.01 / 2.41 | +0.08 / 2.41 |

  The analysis made from WIS2 alone fits NNJA's independent sondes within
  about 4% of the NNJA analysis. It fits the WIS2 reports as closely as the
  NNJA analysis does. Adding WIS2 to NNJA (`nnja+wis2`) leaves the fit to
  NNJA's sondes unchanged (T 1.38 K) and brings the WIS2 surface T2m fit to
  the `wis2` analysis's. `nnja+wis2` costs 280 s of merging on the CPU.

Gaps:

- WIS2 has no GOES or Himawari AMVs that pass the reader's quality index.
  `--earth2-amv` adds them from NOAA's archives (below).
- GK-2A AMI (satellite 811) AMVs have no NCEP subset that HealDA types,
  so they are dropped and counted.
- Only Metop scatterometers are passed (HealDA treats ASCAT as the only
  scatterometer).

#### GOES and Himawari AMVs from the producers' archives (opt-in)

`--earth2-amv goes,himawari` (with a WIS2 `--earth2-obs` mode) or
`woof obs wis2 e2s --amv-direct goes,himawari` adds the satellite winds
WIS2 lacks to `satwnd` (`woof/obs/e2s_amv_direct.py`). Both are read in
place, with nothing mirrored.

- `goes`: GOES-R ABI derived motion winds, full disk, hourly. The reader
  takes them from the `dmw_f_*` and `dmwv_f_c08` groups of
  `bkr/geo/goes18_l2_points.icechunk` and `goes19_l2_points.icechunk`
  (approved 2026-12-18, like GLM). `goes-nodd` reads the same NetCDF files
  from NOAA's `noaa-goes1x` buckets instead.
- `himawari`: Himawari-9 AHI NESDIS winds (NDMW) from `noaa-himawari9`,
  one 10-minute slot an hour. A wind is kept at quality index (no
  forecast) of at least 80 and flag 0.
- Licences: both are NOAA Open Data Dissemination. NOAA (and JMA for
  Himawari) ask for attribution, no implied endorsement, and that modified
  data is not presented as the original. The receipt records the licences.
- GK-2A has no open AMV source. KMA's needs an NMSC key, and HealDA has no
  type rule for it.
- Each wind gets the NCEP dump subset and computation method NNJA files the
  same product under, so HealDA types it the same way.
- WIS2 keeps a satellite's subset-hour it already holds; the direct winds
  fill the rest.

Against NNJA `satwnd` at 2026-11-05T00 (window -45 to +3 h):

- GOES-18/19: the direct winds are NNJA's, one for one. Counts match per
  subset and hour (16.06 M rows). Positions agree within 2 m, speed to
  0.03 m/s and pressure to 0.03 hPa. The one exception is clear-sky water
  vapour (NC005031), which has 6% more winds from the DMWV product.
- Himawari-9: NNJA's JMA winds cover 23 of the 48 hours; NESDIS NDMW covers
  all 48 (3.19 M winds kept). They are different retrievals. Pairs within
  25 km differ by about 1 m/s and 50 hPa (robust sd).
- In `nnja+wis2`, NNJA already holds 91.6% of the direct winds by
  satellite, subset and hour, so they are dropped there. The rest are
  Himawari hours NNJA lacks.

HealDA v2 on pb, same cycle. For this run, WIS2 gives GPS-RO and AMVs;
PrepBUFR and radiances come from NNJA in every analysis, so only the
winds differ. "Before" leaves out the direct winds and uses the old AMV
key. O-A mean / RMSE (m/s or K), at most 3 h from the cycle:

| obs set | `nnja` | `wis2` before | `wis2` direct | `nnja+wis2` before | `nnja+wis2` direct |
|---|---|---|---|---|---|
| NNJA sonde u, n 69 417 | -0.09 / 2.63 | -0.09 / 2.64 | -0.09 / 2.63 | -0.10 / 2.63 | -0.10 / 2.63 |
| NNJA sonde T, n 12 939 | -0.32 / 1.74 | -0.31 / 1.74 | -0.31 / 1.73 | -0.31 / 1.74 | -0.31 / 1.74 |
| NNJA GOES AMV u, n 2.52 M | +0.03 / 2.22 | +0.07 / 2.45 | +0.04 / 2.22 | +0.03 / 2.22 | +0.03 / 2.22 |
| NNJA Himawari AMV u, n 128 k | -0.17 / 2.09 | -0.47 / 2.72 | -0.25 / 2.23 | -0.18 / 2.10 | -0.17 / 2.09 |
| NESDIS Himawari AMV u, n 601 k | -0.09 / 2.30 | -0.20 / 2.53 | -0.05 / 2.19 | -0.10 / 2.30 | -0.07 / 2.23 |

With the direct winds, the `wis2` analysis fits GOES winds as closely as
the NNJA analysis does (2.22 m/s, against 2.45 m/s without them), and
closes most of its Himawari gap. Sondes move by 0.01 m/s or less. In
`nnja+wis2` the new key changes little beyond adding the Himawari hours
NNJA lacks. On pb this cycle's WIS2 PrepBUFR build ran out of 16 GB (a
reader regression, queued separately), so it was not rebuilt here.

#### WIS2 radiances

`woof/obs/wis2_e2s_sat.py` builds the satellite streams as the wide
per-sensor frames `NNJAObsSat(layout="wide")` returns: one row per
footprint, NNJA's columns, and `quality` and `observation_<sensor>` as
fixed-size lists over the sensor's channel axis. The receipt records each
stream's channel axis and channel metadata. HealDA v2 thins radiances
itself, so nothing is thinned here.

Quality control is counted by name in the receipt:

- the store's `quality_flag`;
- each channel's `brightness_temperature_quality`;
- brightness temperatures outside 100-400 K;
- footprints with no valid channel;
- copies relayed by several centres (the first to arrive is kept).

The provider's footprint flags are carried in NNJA's columns
(`scan_quality`, `granule_quality`, `footprint_quality`) for HealDA's
source-flag filter.

HealDA v2 reads three of the streams. `--earth2-obs wis2` and `nnja+wis2`
feed them:

- `amsua`: Metop-B and -C AMSU-A.
  - WIS2 relays EUMETSAT's brightness temperature, with the antenna-pattern
    correction applied. NNJA's `1bamua` is antenna temperature.
  - Each value is converted back by a per-(satellite, channel, field of
    view) line, TA = a + b x TB. The line is fitted on footprints both
    archives hold (`woof/obs/data/wis2_amsua_ta.json`, refit with
    `tools/fit_wis2_amsua_ta.py`).
  - The fit window is 2026-11-01T03 to 11-03T03 (1.42 M pairs, snapshot
    `R24W7D2KCQAGK7V1QC3G`).
  - A channel is kept only if two held-out tests pass (fitted on even
    minutes, tested on odd ones). Its robust residual sd, the median over
    fields of view, must be at most 0.1 K, and at most 2% of its residuals
    may exceed 1 K.
  - Left out: Metop-B 3, 6, 10, 14, 15 and Metop-C 4, 7, 8. Metop-B 3/6/15
    and Metop-C 4 have no NNJA values.
  - Metop-C 8 fits its core (0.070 K), but 7.6% of its held-out pairs (8.7%
    out of sample) are 1-2 K off. The errors come in whole scan lines and
    are symmetric in sign.
    - Field of view, time of day, scene brightness temperature, along-scan
      noise, line-to-line jumps and inter-channel consistency in WIS2 all
      fail to predict them.
    - So the channel is dropped rather than screened, as the user decided
      on 2026-12-16.
  - Out of sample (11-03T03 to 11-05T03, 1.39 M pairs), converted WIS2
    minus NNJA on every kept channel has:
    - a mean within 0.014 K;
    - a robust sd of 0.005-0.09 K;
    - at most 0.2% of pairs beyond 1 K.
  - Before conversion the mean was +0.3 to +1.6 K.
- `iasi`: Metop-B and -C IASI on HealDA's 32 channels.
  - Radiance comes from SCRA x 10^-scale and is converted by Planck
    inversion, as Earth2Studio converts `mtiasi`.
  - EUMETSAT's global product (`eps_o_red_l1`) is the 500-channel set, so
    739, 4059 and 4849 are NaN on 78% of footprints. The other 29 channels
    are present on every footprint, with medians of 215-270 K.
  - NNJA's `mtiasi` and CrIS are empty for that cycle, so there are no
    IASI or CrIS departures against NNJA yet.
  - That product numbers fields of view 0-119. Every other copy, and NNJA,
    numbers them 1-120, so the global product's numbers are moved up by
    one.
- `cris`: NOAA-20 and -21 CrIS FSR on HealDA's 32 channels. The scan
  position is the field of regard, and the detector is the field of view.

Other streams are written only when named, for fine-tuning. Unmodified
models never read them. Each uses the same per-sensor frame under its own
name (`woof obs wis2 e2s --streams ...`):

- `amsua_tb`, `atms_tb`, `mhs_tb`: the brightness temperatures as relayed.
  ATMS and MHS have no published per-footprint correction back to antenna
  temperature, so HealDA's `atms`/`mhs` streams are not fed. WIS2 carries
  ATMS from NOAA-20 and -21 only (no Suomi NPP).
- `mws`: Metop-SG-A1 MWS.
- `mwhs2`, `mwts2`: FY-3D/E.
- `seviri_asr`, `fci_asr`: Meteosat-9/10 and -12 all-sky radiance segments.
  - The observation is the clear-sky mean brightness temperature.
  - Beside it are the all-sky mean, the clear-sky sd and the cloud amounts.
  - The visible channels 1-3 carry no brightness temperature.
- `ami_csr`: GK-2A AMI clear-sky radiances.

Channel metadata covers frequency or wavenumber, polarisation and noise
where published, with the source. Gaps: the polarisation of MWHS-2 and
MWTS-2, and noise for every sensor but ATMS.

The other Earth2Studio DA models:

- HealDA v1 reads long `amsua`/`atms`/`mhs`/`amsub` frames. Only `amsua`
  applies, and woof has no HealDA v1 run path.
- AIDA (`earth2-aida`) reads `1bamua` (antenna temperature, as here),
  so WIS2 `amsua` feeds it. Its `mtiasi` slot reads radiances on its own
  616 channels, which WIS2's IASI frame does not carry (see the next
  section).

Cost: a 48 h window reads every row's time, then the radiance chunks the
window touches, 6 h at a time.

- The 2026-11-05T00 HealDA window (11-03T03 to 11-05T03) on pb:
  - IASI: 7.91 M footprints (Metop-B 3.97 M, Metop-C 3.94 M) in 74 min,
    peak 12.2 GB;
  - CrIS: 11.6 M footprints in 17 min, peak 11.9 GB;
  - AMSU-A: 2.3 M footprints.
- Memory: free-threaded CPython 3.14.10 kept the memory that one thread
  frees for another (CPython gh-161420, fixed in 3.14.11). zarr decodes
  chunks on worker threads and frees them on its event loop, so every
  decoded IASI chunk stayed resident: a 12 h window held 12.8 GB while
  Python's own allocations stayed under 0.1 GB. The pixi environments now
  pin `python-freethreading >= 3.14.11`, and the reader keeps all pieces
  in one process. On an affected interpreter (free-threaded or run with
  `PYTHONMALLOC=mimalloc`, before 3.14.11 or on 3.15 before 3.15.3), each
  6 h IASI piece still runs in a child Python
  with zarr's fetches capped at 2.
- Keep a memory cap on a build. Uncapped, the first radiance build reached
  20 GB on pb and the kernel killed other processes.

### WIS2 live feed (opt-in)

`woof obs wis2 live collect --spool DIR [--minutes N]` subscribes to a WIS2
Global Broker and spools the objects the WIS2 archive would hold.
`woof obs wis2 live e2s --spool DIR --init T --out OUT` writes the same
frames as `woof obs wis2 e2s`, for windows the archive (built every 12 h)
has not reached. `WOOF_WIS2_LIVE=<spool>` makes `--earth2-obs wis2` (and its
merges) read the spool instead of the archive. Live frames are rebuilt every
time and never reused as archive frames.

- Collection (`woof/obs/wis2_live.py`, needs `paho-mqtt`): MQTT v5 over TLS,
  QoS 1, clean start, the brokers' public `everyone`/`everyone` login, and
  a generic client id (`woof-wis2-<random>`). Downloads send only
  `User-Agent: woof-wis2-live`.
  - It takes notifications whose canonical link is the archive's own Global
    Cache (Met Office/NOAA, `wis2globalcache`). `--any-cache` also takes the
    other caches' copies.
  - Dedupe follows the WIS2 Guide: by message `id`, then `data_id` and the
    archive key (a later `update` replaces). Every body is checked against
    its integrity hash.
  - Notifications wait in a bounded queue; when it is full, they are
    dropped and counted rather than stalling the broker. The spool is
    bounded in bytes (20 GB) and age (51 h), and the oldest objects go first.
  - A lost connection is retried with backoff (1 s to 2 min). After three
    failures it moves to the next broker.
  - `receipt.json` records each session's brokers, topics, connected spells
    and counts.
- Frames (needs `planetary-datasets` and `eccodes`): the spooled objects go
  through the archive's own decoders (planetary-datasets' WIS2 targets) into
  a local store laid out like `bkr/obs/wis2.icechunk`. The unchanged frame
  builders then read that store. The receipt names the spool (`live:<dir>`)
  and its coverage, and says whether the window is fully covered.
- How it differs from the archive:
  - An object's arrival time is its notification `pubtime`.
  - Only objects announced while subscribed are held. A HealDA window
    (-45 to +3 h) needs 48 h of collection.
- Smoke run (Mac, 2026-12-18, `globalbroker.meteo.fr`): 6 min of collection
  took 34 214 notifications, 0 reconnects. It stored 2 767 objects
  (321 MB). It skipped 28 300 other-cache copies and 3 102 objects no
  target reads, and caught 45 duplicates. Building the frames took 98 s for
  init 2026-12-18T00, window -1 to +1 h:
  - 72 459 `prepbufr` rows and 16 375 `surface` rows;
  - 8 868 `gpsro` and 96 351 `satwnd` rows;
  - 9 660 `amsua`, 24 300 `mhs_tb` and 27 902 `iasi` footprints.
### AIDA (WindBorne WeatherMesh-5c) analysis (opt-in source, CUDA only)

`earth2-aida` runs AIDA, WindBorne Systems' WeatherMesh-5c data
assimilation model, through Earth2Studio 1.0's `AIDA` wrapper. It starts
from the IFS ENS member 1 open-data analysis and the previous day's
OISST, then updates it every 3 h with NNJA or WIS2 reports
(`--earth2-obs`, as for HealDA v2). It writes one global 0.25° lead-0
frame in the `earth2-pl13-q-netcdf-v1` layout. Two updates are run at
00/06/12/18 UTC and three at 03/09/15/21 UTC, so the background falls on
an IFS ENS cycle. Other hours are refused. The receipt records the
background, the update count, the observation count per slot and a gap
matrix of what AIDA reads against what NNJA and WIS2 hold. WIS2 feeds
AMSU-A, GPS-RO, soundings, AMVs and surface reports. MHS, ATMS and IASI
radiances come from NNJA only. The WindBorne sounding slot stays empty
without a WindBorne API key.

It runs on CUDA 13 only (the `da-aida` extra, weathermesh-5c from its git
revision with torch kept at 2.14.1), and is refused on Metal by name:
its attention is a Triton kernel and its fp16 autocast is CUDA-only.
Weights are CC BY 4.0 by WindBorne Systems, Inc.
(huggingface.co/windborne/weathermesh-5c). The same revision also carries
a contradictory "Private preview notice" `NOTICE.md`, and woof follows
`LICENSE.md` and the model card (user decision, 2026-12-18). The runtime
is Apache-2.0. Its optional LGPL NCEPLIBS-bufr installer is never
installed or called, and nothing is added to the wheel. No default
changes ([docs/public/EARTH2.md](EARTH2.md#aida-windborne-weathermesh-5c-analysis)).

On an RTX A6000 at 2026-11-05T00 (NNJA), the analysis took 124 s with an
11.5 GiB GPU peak. Against NNJA sondes within 1.5 h, the RMS of O-A was
1.49 K for T and 2.98 m/s for v, against 1.39 K and 2.87 m/s for HealDA v2
and 1.55 K and 3.34 m/s for the 6 h IFS ENS background forecast (O-B). The
inputs differ (EARTH2.md has the full table and the caveats).

### Off-cycle Earth-2 analyses (any minute)

`earth2-aida` and `earth2-healda-v2` take `--cycle` to the minute
(`--cycle 2026-11-05T07:40`); other sources still take whole hours. On
their usual clocks nothing changes, bit for bit.

- AIDA off its three-hour clock runs two updates from a background at
  T-6 h, taken from the latest IFS ENS member 1 forecast whose leads land
  on or bracket it. Two bracketing leads are blended per variable
  (accumulations as rates). OISST is interpolated between the bracketing
  12 UTC days, or the earlier day is held. `--da-background gfs` and
  `--da-background woof:<forecast folder>` are opt-in and outside AIDA's
  training distribution. `--da-background-init`, `--da-background-leads`
  and `--da-obs-half-width` (narrow only) are diagnostics.
- Earth2Studio 1.0.0 picks the hourly report files within 2 h of each
  update, which at 07:40 dropped the files with the 06 and 09 UTC
  synoptic reports. Off the hour woof picks the files overlapping each
  update's window, by an in-process override.
- HealDA v2's loaders take only three-hour clock times. Off the clock it
  runs at the nearest one (07:40 at 09:00) with every report moved by the
  same offset, so each keeps its offset from T; the model's time of day is
  the clock time's.
- The receipt records the plan (init, leads, weights, per-variable
  blend), the SST days, the binning and `time_of_day_out_of_training`.
  The frame and prep-arguments handoff carry the minute, and `woof domain`
  keeps it in `[fetch].cycle`.
- A hex region starts at the minute: `woof hex regional --source
  earth2-aida --cycle 2026-11-05T07:40 --boundary-source gfs`, or
  `woof go` on hex with `[fetch].initial_source`. The init and forecast
  start at 07:40; the boundaries keep the boundary source's clock from
  its last boundary time at or before the start (07:00 on GFS, 06:00 on
  IFS) and are interpolated in time to 07:40. `earth2-aida` is now a hex
  start row beside `earth2-healda-v2`. Whole-hour runs are unchanged.

WRF starts at the minute with an Earth-2 analysis as
`[fetch].initial_source` beside a whole-hour boundary source and cycle.
The analysis is fetched at the start (07:40), and the preparation
retimes the boundary series onto 07:40 + k x the source's step, each time
a linear blend of the two bracketing source times; accumulations are
refused. A minute start without a separate analysis, or fetched as
posted, is refused by name. Whole-hour starts are unchanged.

An Earth-2 forecast row starts from such an analysis at any minute.
`--earth2-ic-source earth2-healda-v2` (or `earth2-aida`; `--ic-source` on
`woof earth2`) runs the analysis at T and at each input-history time the
row reads (T-6 h, T-12 h). `--earth2-ic-analysis DIR` adopts a finished
analysis folder after checking its model, cycle and frame hash. The
forecast then steps from those fields. Rows whose inputs the analysis
lacks are refused by name, with the reason:

- missing variables (`tp06`, relative humidity);
- grid (AIDA has no -90 row; nothing is regridded);
- needs HRRR (StormCast);
- needs forcing (ACE2);
- IFS-only inputs (AIFS).

`earth2-run.json` records an `ic_analysis` block. Adopted frames are
opened and checked (whole globe, every input variable), and the runner
checks the model's input times and selects its grid exactly.
`WOOF_EARTH2_ANALYSIS_PYTHON` (or `WOOF_EARTH2_ANALYSIS_ENV`) runs the
analyses in their own interpreter. The hourly IC sources
still refuse a minute and name this route. Whole-hour runs from them are
unchanged; only the table hash moved.

- `woof earth2` regional and nest jobs at a minute run setup, fetch, prep
  and sim (`woof earth2 --model fcn3 --ic-source earth2-healda-v2 --cycle
  2026-11-05T07:40 --area ...`). `woof domain` and `cyclone-setup` take
  `--earth2-ic-source` and write it as `[fetch].earth2_ic_source` beside
  the minute `[fetch].cycle`; the WRF start is the cycle at lead 0. The
  forecast frames are already at 07:40 + k x step, so nothing is
  retimed. `woof go` takes the config: it names the analysis to its
  fetch, and `verify_handoff` checks the receipt's `ic_analysis` block.
  A minute without an Earth-2 analysis IC is still refused by name, and
  whole-hour configs and argv are unchanged.

On pb at 2026-11-05 (NNJA), the RMS of 2 m temperature O-A against
surface reports within 1.5 h was 2.82 K for AIDA at 07:40 (O-B 2.90 K)
and 2.66 K for HealDA v2 at 07:40 (O-B 2.90 K). The whole-hour brackets
were 2.57 K at 06:00 and 09:00 (AIDA) and 2.55 to 2.63 K (HealDA v2).
AIDA's small gain at 07:40 is a known limitation: 07:20, 08:00 and 08:20
gain 0.23 to 0.27 K, and the cause is not found.

No default changes. Details in
[docs/public/EARTH2.md](EARTH2.md#off-cycle-analyses-any-minute).

### Earth-2 analysis ensembles (opt-in)

`earth2-aida` and `earth2-healda-v2` make ensemble initial conditions
with `woof fetch --member 0,1,...` and at least one of:

- `--da-obs-thin FRACTION`: a different stratified subset of reports per
  member, by stream, platform and 10 degree box;
- `--da-obs-perturb SCALE`: Gaussian noise of SCALE x the WRFDA OBSPROC
  observation error (`obserr.txt`, by platform, variable and pressure)
  on conventional reports;
- `--da-background-members` (AIDA only): member k starts from IFS ENS
  member k + 1. HealDA v2 refuses it.
- `--da-inflate ALPHA` (opt-in, with one of the above): member k past 0
  becomes `x0 + ALPHA (x_k - x0)` about the control.

The same pieces are importable without the Earth2Studio runtime as
`woof.ml_da_members` (`plan`, `member_observations`,
`aida_background_member`, `inflate`; numpy and pandas only, opt-in, same
seed gives the same members).

`--da-obs-deny TYPES` drops observation types from every member, and
from a single analysis. Seeds are `SeedSequence(--seed).spawn(N)`, with
the default derived from the row and cycle. Member 0 is the unperturbed
control, bit for bit today's analysis, and a fetch with none of the
options is unchanged. The model is loaded once and looped over the
members. Frames are named `earth2-<row>-<T>-mNNNN-f0000.nc` and the
receipt's `analysis_ensemble` block records the seeds, noise ids and
per-member counts. The member handoffs serve WRF (`verify_handoff`) and
hex (`--members earth2-aida:m0000-m0009 --earth2-input DIR`).
`prep_handoff` now takes a minute cycle. `tools/earth2_da_spread_skill.py`
scores spread against the RMSE of the ensemble mean using NNJA PrepBUFR.

No default changes. Details in
[docs/public/EARTH2.md](EARTH2.md#ensemble-initial-conditions-from-the-analysis-rows).

## Data sources, products and tooling

### More data sources

the Met Office global and UKV models, DWD ICON
(global and the machine-learning variant) and additional mapped routes.

The child of a nested WOOF-DA free forecast starts with its parent's leaf
water and sea-ice thickness, each from the parent cell it lies in.

### GFS lake and snow choices on a downloaded run

A `[case_data]` table
that holds only `gfs_lake_skin`, `gfs_lake_ice` or `gfs_snow_convention`
stays on `woof go`'s fetch route (including `--prepare-only`); upstream
sends any `[case_data]` table to the declared-inputs route, where a GFS
download cannot run. A table with any other key routes as upstream's does.

### Observed snow and sea ice at the start (opt-in)

On the WRF route the SNODAS snow analysis replaces the forcing's snow water
and depth over CONUS for every land model, by default
(`woof/ingest/snow_analysis.py`, opt-out `WOOF_SNOW_ANALYSIS=off`). Since
2026-12-17 the HRRR-hierarchy start (`hrrr_hierarchy_direct._surface_state`,
where it re-prepares a surface) and the `metem` (met_em) start pass the seam
their domain context too, so they take SNODAS by default with the same
opt-out; before, they started from the forcing's snow.

**Prepared starts are bound to these settings.** `WOOF_SNOW_ANALYSIS`,
`WOOF_SNOW_COVER`, `WOOF_SEA_ICE_ANALYSIS`, `WOOF_SEA_ICE_THICKNESS` and the
hex `WOOF_HEX_SNOW_ANALYSIS`, `WOOF_HEX_SNOW_COVER`,
`WOOF_HEX_SEA_ICE_ANALYSIS` and `WOOF_HEX_NOAHMP_SNOW_TINIT` enter the
prepared-cache identity (`surface_start_env`, `woof/ingest/surface_start_env.py`)
and the hex gfs_v17 companion cache key. A cache prepared under one setting
is refused (named, re-prepare) under another, where it used to be reused.

**Hex R1 Noah-MP snow start.** The WOOF-ArWen column seam starts its Noah-MP
snow pack with `noahmp_snow_tinit = 2` (a conduction profile between skin
and top soil), as the WRF route does by default. It already ran 2 through
the RunConfig default; this is now pinned by a test and has a restore:
`WOOF_HEX_NOAHMP_SNOW_TINIT=1` is WRF's isothermal SNOW_INIT. Hex R2 (MPAS
Noah-MP v5) has no such option. Note: `physics.mode = exact` does not set it
to 1 on R1 or on the WRF route (only a strict `GPUWM_WRF_EXACT=1` process
does); that is unchanged.

On hex the analysis is opt-in: `woof hex init --snow-analysis snodas` (or
`WOOF_HEX_SNOW_ANALYSIS=snodas` for every road that runs the init door).
Each covered land cell takes the SNODAS mean over its own footprint, so
variable-resolution meshes average over each cell's width. The init's
2000 kg m-2 ceiling and its `snowc` rule are then applied again. The init
receipt's `observed_snow` block names the analysis file, its time and its
licence. The default (off) leaves the init byte-identical. SNODAS is NOAA
NOHRSC data (public domain, NSIDC G02158) and covers CONUS only.

Outside CONUS there is an opt-in correction from the IMS snow-cover map:
`WOOF_SNOW_COVER=ims` on the WRF route, or `woof hex init --snow-cover ims`
(`WOOF_HEX_SNOW_COVER`) on hex (`woof/ingest/snow_cover.py`). It reads the
same IMS 1 km and 4 km files and the same Rust sampler as the lake-ice
start, and applies NCEP's `snow2mdl` rule. Where at least half of a land
cell's footprint is snow-covered, a pack shallower than 0.05 m is raised to
0.05 m and 10 kg m-2, using the start's 5:1 depth rule. Where less than half
is snow-covered, the forcing's pack is removed. It runs before SNODAS, so
SNODAS still decides inside CONUS. IMS maps the Northern Hemisphere only
and is a US Government work (NSIDC G02156). The receipt's `snow_cover`
block records the file, its digest and the counts.

### Kain-Fritsch memory at a hex cold start (opt-in)

A hex start that is not a restart sets every column's Kain-Fritsch counter
`nca` to -100 s (MPAS `init_convection`): every column is eligible on the
first call and nothing is held. A restart reads `nca` and its companions from
the restart stream. `WOOF_HEX_KF_STATE=<file>` is the third road: name an
MPAS-layout NetCDF file (a restart, history or diagnostics file of an earlier
run on the same mesh) and the cold start takes the scheme's state from it
(`woof/hex/mpasphys/kf_start_state.py`, both the MPAS v8.4.2 and the RRFS
framework initialisations): `nca`, the held tendencies (`rthcuten`,
`rqvcuten`, `rqccuten`, `rqrcuten`, `rqicuten`, `rqscuten`), the held rain
rates (`raincv`, `cuprec`), `cubot`, `cutop` and the `w0avg` trigger memory.
Cells are matched by `indexToCellID` (by position when the file has none) and
`latCell`/`lonCell` are compared: a different mesh is refused, not
interpolated. A column with `nca > 0` whose held tendencies the file does not
carry is reset to -100 and counted in the receipt (a positive counter with
zero held rates would silence convection for that long without applying any).
Non-finite words, a scheme other than `cu_kain_fritsch`, and a restart start
are refused. The receipt goes to stderr as a `kf_start_state` JSON line and to
the session as `kf_start_state_receipt`. Unset, nothing is read and the start
is the shipped one word for word. A WRF restart's `NCA` is not accepted:
WRF's levels are not this mesh's, so its held tendencies cannot be placed.

**Snow-depth data assimilation (opt-in, not WRF).** There is a 2-D optimal
interpolation of WIS2 SYNOP snow depth (`woof/ingest/snow_depth_da.py`). It
follows Brasnett (1999) with ECMWF's operational parameters (de Rosnay et al.
2014) and is written from the papers. It runs last among the snow passes:
`WOOF_SNOW_DA=oi` on the WRF route, `woof hex init --snow-da oi`
(`WOOF_HEX_SNOW_DA`) on hex, `woof run --wrfinput DIR --snow-da oi` for a
cycled WRF leg, and `woof obs snowda apply FILE` on a wrfinput or an MPAS
init/restart between cycles. Both variables are in the prepared-start
identity, and `--snow-da` is bound into the run's import receipt and
checkpoint identity. The solve is exact and
deterministic, a host step at preparation, so CUDA and Metal hosts get the
same words. It is off by default.
Limitations:
- No WRF oracle exists for it.
- SNOTEL is kept for verification only.
- `woof hex cycle` does not run it for you: give it a parent init made with
  `woof hex init --snow-da oi`.
- `--snow-da` refuses a layered Noah-MP restart (a `--restart-from` wrfrst
  of a Noah-MP run).
- `WOOF_WIS2_QC=1` (off by default) drops WIS2 values the store's own per-variable
  quality columns flag (snow DA, `woof obs` snow-depth scoring, `woof grad obs`, the hex
  station wind and radiosonde referees).
- The `bkr/obs/wis2.icechunk` snow depth starts 2026-10-06 (current through
  2026-12-21 when checked).

Observed sea ice at the start is **the default on the WRF route** (user decision
2026-12-17) and opt-in on hex, through one reader
(`woof/ingest/sea_ice_obs.py`, rows in
`woof/data/surface_obs/sea-ice-sources.v1.toml`):

- **Concentration.** `osisaf` reads the EUMETSAT OSI SAF OSI-401 10 km
  analysis (CC BY 4.0, with attribution). `nsidc` reads the NOAA/NSIDC
  25 km climate data record (G02202 v6, then the near-real-time G10016 v4).
  Both are polar stereographic and use the ellipsoid declared in the file.
  Each cell takes the mean over its own footprint; when an analysis is
  missing, the start uses up to 3 earlier days, then keeps the forcing's ice.
- **WRF route, the default.** Before: the forcing's fraction, rounded at 0.5
  (or kept under `fractional_seaice = 1`), over a constant 1 m of ice.
  After: with `WOOF_SEA_ICE_ANALYSIS` unset, a correct-mode run (prognostic
  ice on, not `GPUWM_WRF_EXACT=1`, not `physics.mode = exact`) writes the
  OSI SAF fraction (NSIDC where OSI SAF has no file) into SEAICE/XICE on
  open-sea cells only (lakes keep their own ice). A newly iced cell has its
  skin temperature capped at 271.4 K. The fraction then goes the way the
  forcing's did: rounded at the land model's threshold, or kept fractional
  under `fractional_seaice = 1` (not made the default: it costs Noah and
  Noah-MP 1.5-2x native surface work). Nothing is fetched for a domain with
  no open sea poleward of 35 degrees. No analysis for the date, or a fetch
  that fails, is logged (`note: sea ice: ... keeps the forcing's ice`) and
  the start is the old one; it never fails a preparation.
  Restore the old start with `WOOF_SEA_ICE_ANALYSIS=off`; `osisaf` or
  `nsidc` names one analysis only (and applies in exact mode too).
- **Hex.** `woof hex init --sea-ice-analysis osisaf|nsidc`
  (`WOOF_HEX_SEA_ICE_ANALYSIS`) rewrites the SEAICE records of a copy of
  the WPS intermediate before the init reads it; the forcing's own land is
  left alone. Use `--frac-seaice yes` to keep the fraction.
- **Thickness.** The default (`WOOF_SEA_ICE_THICKNESS` unset or `auto`)
  starts woof's prognostic ice at 1 m in the Arctic and 0.5 m in the
  Antarctic, where it used the single constant `seaice_initial_thickness`
  (1 m). A run that sets `seaice_initial_thickness` to anything but 1.0, or runs under
  `GPUWM_WRF_EXACT=1`, keeps the constant. `WOOF_SEA_ICE_THICKNESS=constant`
  restores the old start; `hemisphere` forces the prior. A start that carries
  its own thickness keeps it. The same ice owner runs on hex's generic seam,
  so its atmosphere-only start takes the same default.
- **Receipts.** Each analysis records the analysis files, digests, licence and
  counts. CS2SMOS and PIOMAS thickness are not used.

### Applied tooling

wind-energy siting, hindcasts and power products,
storm-track planning, and delete-after-commit backpressure and domain
selection for upstream's Icechunk store export
(`[output] icechunk_delete_after_commit`, `icechunk_domains`), and
store-only S3 credentials for a store in another account
(`WOOF_ICECHUNK_AWS_*`, read by the writer alone).

### PV power conversion (opt-in, non-WRF)

`woof.solarfarm` turns forecast
irradiance into per-site DC/AC power (Perez, IAM, SAPM/Faiman, PVWatts or
CEC single diode, trackers with backtracking, row shading, bifacial, snow),
word for word with pvlib 0.13.1 on darwin-arm64 and linux-x86_64 fixtures,
plus one domain guard: zero light (GHI exactly 0) gives exactly 0 POA, DC
and AC where pvlib's Perez returns NaN.
`[output] solar_sites = "sites.csv"` runs it inside a forecast: every step
gathers the model's GHI/DNI/DHI and weather at each site, and each history
write adds a `solar_d0N_<time>.nc` sidecar of per-site and farm power.
On hex, `--physics solar_sites=FILE` writes the same sidecar from the
mesh's cells, and `--physics swint_opt=1` runs WRF's every-step shortwave
on the generic column seam, bitwise the WRF route's on the same inputs.
`--physics solar_history=1` adds `swddir`, `coszr` and `swdownc` to the
history. An MPAS v8.4.2 suite (`--physics-suite convection_permitting`, RRTMG
shortwave, one card, a mesh that does not move) takes the same two keys and
writes the same sidecar from its own surface words; its shortwave is held
between radiation calls, its checkpoints carry the open window, and `solar_history=1` adds `swdnb`, `swddir`,
`swddni`, `swddif`, `coszr` and `swdnbc` to the `output` stream.
The suite also takes WRF's `--physics swint_opt=1` (the same swint kernels
at MPAS's zenith cosine, `gsw` included, so Noah follows the sun),
`swint_opt=2` (its FARMS service) and `couple_farms=.true.` (FARMS's
shortwave for Noah and the sea ice), the `solar_tsi_opt` keys, and HRRR's
`alb_sol=1`, where `sfc_albedo` becomes the sun-angle albedo. `aer_opt=1`
and `2` give its RRTMG shortwave the WRF route's Tegen or user aerosol. The `woof hex regional` rows `solarfarm-1km` and `solarfarm-3km`
run WRF-Solar's physics on a variable-resolution mesh.

### Precipitation-type algorithms and the Cobb snow ratio

**Default changed (2026-12-17, user decision).** The rendered
`precipitation_type` product, the `categorical_*` planes and the ensemble type
probabilities now use the HRRR-style `hydrometeor` type. Before: the in-house
frozen-share heuristic (mixed cells set rain and snow together; now one class
per cell). Restore the old product with `GPUWM_PTYPE_METHOD=heuristic`. It is
a post-processing product: model state, exact mode and every parity pin are
unchanged, and no gate compares it with WRF or UPP. Stores imported under the
old default are not reused (the importer key is salted).

`GPUWM_PTYPE_METHOD` (importer option `ptype_method`) selects an alternative
for the same four categorical fields, on the WRF route and on hex histories
read through the same importer:

- `heuristic`: the old in-house frozen-share rule.

- `hydrometeor`: UPP `CALWXT_EXPLICIT`, driven by the lowest-level hydrometeor
  fall flux (frozen share is the snow ratio, graupel's share of the frozen
  flux stands in for the rime factor).
- `bourgouin`: UPP `CALWXT_BOURG` (energy method). Its transition-zone random
  draw is a fixed hash of the cell index, so a field is reproducible.
- `ramer`: UPP `CALWXT_RAMER` (wet-bulb ice fraction).
- `dominant`: UPP `CALWXT_DOMINANT` vote over the three above.

`bourgouin` and `ramer` are checked against the UPP Fortran itself on 4000
random soundings (`rustwx-calc/tests/upp_gate/run.sh`): zero mismatches. The
other two follow the UPP source and are covered by unit tests. Ensemble
probabilities of each type: `rw_ensbatch --field ptype_rain|ptype_frzr|ptype_ip|ptype_snow --products prob`
(members imported with the same method).

`snow_cobb_window` is the window snowfall with the Cobb and Waldstreicher
(2005) snow-to-liquid ratio at each interval end (lift-weighted ratios of the
cloudy layers). The algorithm is as published and checked against the paper's
worked example; the paper gives the temperature-to-ratio curve only as a
figure, so `rustwx-calc/src/cobb.rs` carries a reconstructed table (anchored
at -25 C = 10:1, 50:1 cap) that a verified table can replace in one place.

Pressure-level ML members: the Bourgouin and Ramer operators take a column
built by `ptype::column_from_pressure_levels` (T, q, height on levels plus 2 m
and surface pressure), so a member with those fields supports them; no member
carries lowest-level hydrometeors, so the default `hydrometeor` and
`dominant` are not available there (a member needs `bourgouin` or `ramer`), and the Cobb ratio needs vertical velocity on levels. The
reader and writer for Earth-2 member stores are not wired yet.

### Per-level interval-mean wind (opt-in, non-WRF)

`[output] level_wind_mean = true` folds every model step into
`U_LEVMEAN`, `V_LEVMEAN` (grid-relative, destaggered), `W_LEVMEAN` and
`WSPD_LEVMEAN` (the mean of the speed) on every mass level, time-weighted
over each history interval, with `LEVMEAN_WINDOW_S`. It resets and restarts
exactly as the hub-height window does, runs on CUDA and Metal, and is kept
by the `full`, `severe` and `energy` presets.

### ERA5-style names in the Icechunk store

`--output-format icechunk`
names a new store's arrays as planetary-datasets names its stores
(ARCO-ERA5's names): `T2` is `2m_temperature`, `U10`
`10m_u_component_of_wind`, `PSFC` `surface_pressure`, MPAS's `theta`
`potential_temperature`. Each renamed array keeps its native name in
`source_name`; WRF's grid dimensions become `x`, `y`, `model_level`. The
table is `woof/data/icechunk_names.json`. A store written before keeps its
native names on resume, and `woof.io.icechunk_names.open_history` reads
either kind with either set of names. The netCDF wrfout keeps WRF's names.

### A run's full config is stored in its Icechunk store

Every Icechunk
write (the history writer behind `--output-format icechunk`, `woof
icechunk-export`, the site and gridded stores, `ml-export`, the NN tap)
records the run's resolved configuration in the root group attributes:
`woof_run_config` (the user's config text, the loaders' fully resolved
config with every default filled in, the woof version and git commit, the
backend, the physics/numerics mode, every active `WOOF_*` opt-in such as
`WOOF_TEMPO_GLIBC_TABLES` and `WOOF_MAC_NATIVE_LIBM`, and an ensemble
member's seed and perturbation record), `woof_run_config_schema` and
`woof_run_config_digest`; the commit message ends `[woof_run_config
sha256:...]`. A restart under a different config never overwrites it: the
replaced document joins `woof_run_config_history`. Keys and values that look
like credentials are redacted (`<redacted>`); paths and names in the config
are kept, so share a store as you would the config. `woof icechunk config
STORE` prints it (`--text`, `--digest`, `--history`); only metadata is
written, the arrays are word-identical. A store written before has none.
The history writer needs the rebuilt `rw_icechunk` (an older binary is
refused by its ABI marker).

### Lakes

`lake_state_source = "era5"` or `"auto+era5"` (opt-in) starts
lakes outside GLSEA from ERA5's FLake lake state (keyless, Google ARCO),
including the CLM lake column's profile, instead of the forcing's skin (on
the GFS route, the nearest GFS water: 286-291 K for the Alpine lakes on
2026-11-09). The forcing's ice analysis stays in charge of which lakes are
frozen. Against Eawag's Simstrat on six Swiss lakes, the error of the
starting lake temperature falls from 4.5 K (warm) to 2.7 K (mostly cold),
but ERA5 is worse at Constance and Maggiore
([docs/lake-state-initialization.md](../lake-state-initialization.md)).
`woof go --lakes clm` turns on WRF's CLM lake model with WPS bathymetry and
this initial state on every domain in one opt-in; `--lakes ic` sets only the
initial state ([docs/lakes.md](../lakes.md)).
`[static.highres] fields = "lakes"` (opt-in) takes the lake extent from
CGLC-MODIS-LCZ 100 m land cover. WPS's 30-arc-second lakes cover glacier
and rock and sit about 1 km north of the shoreline: on the Alps 1 km
domain, 480 lake cells above 2000 m became 8 real reservoirs
([docs/high-resolution-static-geography.md](../high-resolution-static-geography.md)).
**Recommended on the WRF route where lakes matter:** `--lakes clm` with
`fields = "lakes"` (both stay opt-in). On the Alps 1 km case, lake-shore
T2 bias/RMSE went from +1.66/2.34 K to +0.43/1.49 K and 10 m wind RMSE
from 1.86 to 1.44 m/s (25 SMN stations, 24 h). Caveats
([docs/lakes.md](../lakes.md#recommended-settings)): the Great Lakes cool
2-3 times as fast as GLSEA (WRF's CLM lake), lake-effect cores are
over-intense (50 mm FSS .81 to .70 at 9 km on Buffalo, Nov 2022),
the lake model needs the `lake_depth` geography (`woof fetch-geog`, 2.4 MB, 1.9 GB unpacked; unless `use_lakedepth = 0`), and hex
R2 lakes start about 1.4 K
cold unless `lake_state_source` is named.
On the hex MPAS-suite route, `--physics config_clm_lake_backend=hex-cuda`
(opt-in) runs WRF's CLM lake on the LAKEMASK cells of `--surface-statics`,
bitwise to WRF's lake kernel on the same inputs. It starts from lakeini on
the skin temperature, or, with `--physics lake_state_source=auto|era5|...`,
from the bound GLSEA/ERA5 lake state as hex R1 does. It is refused with SST updates, OML, restarts, checkpoints, moving regions and
multi-rank or LTS runs
([mpas-physics-seam.md](../../components/hex/docs/manual/mpas-physics-seam.md)).

### Space weather (opt-in, beyond WRF/MPAS)

`solar_tsi_opt = 1` drives
every shortwave scheme with a time-varying total solar irradiance (the NOAA
NRLSSI2 CDR with `solar_tsi_source = "nrlssi2"`, or your own CSV/netCDF)
instead of WRF's fixed 1370 W m-2. `solar_tsi_mode = "absolute"` uses the
measured TSI (about -0.6 % shortwave); `"relative"` keeps 1370 and adds only
the solar-cycle and sunspot variability (TSI fell by about 2 W m-2
between 1 and 8 May 2024). It works on the WRF route and on hex's generic column seam
and MPAS-native radiation suite
(`--physics solar_tsi_opt=1`), and it is refused with FARMS (`swint_opt = 2`).
`solar_ssi_opt = 1` adds the spectral change: the NOAA CDR's daily solar
spectrum moves RRTMG SW's source between its 14 bands (200-263 nm about
+2.5 % in 2024 against the cycle-24 mean) with the total unchanged, for
legacy RRTMG and RRTMG-K; NRLSSI2's 200-263 nm band follows SORCE's observed
one (daily correlation 0.79, the same 27-day amplitude). With RADM2
chemistry it also scales Fast-TUV's extraterrestrial flux per wavelength
bin: solar maximum against minimum moves J(O1D) by about 0.2 % and J(NO2)
and J(HCHO) by about 0.1 % in the troposphere. Hex's generic column seam
takes both, bit for bit the WRF route's, and hex's MICM chemistry with
TUV-x photolysis takes the same factor on TUV-x's 156 bins (120-735 nm).
On hex the seam reads the series for the whole forecast when it is built,
as the WRF route does. So an `nrlssi2` run across 31 December reads both
years' files, and a series that ends before the forecast does is refused
before the first step, not at the first radiation call past its end.
`woof spacewx ionosphere` computes an IRI-type climatological ionosphere on
the GPU on a global grid: foF2, hmF2, foE, F1 and vertical TEC, from the
CCIR/URSI maps, IGRF-14 and F10.7 (GFZ). Against the IGS GNSS TEC maps it
has a correlation of 0.90 on 1-3 May 2024 and 0.81 during the 10-12 May
storm, and it reads about 25 % low at this solar maximum
(`tools/spacewx_gim_validate.py`). `--storm` adds a storm-time foF2
correction, woof's own fit of filtered ap on CODE GNSS maps (2015-2023).
In the 2024 storms it raises the pattern correlation with GNSS TEC, and
it lowers the storm-hour foF2 RMSE at 12 ionosondes from 2.46 to 2.14 MHz.
It overshoots the May 2024 negative phase.
`spacewx_ionosphere_opt = 1` writes the
same ionosphere into every WRF-route history frame (`IONO_TEC`,
`IONO_FOF2`, `IONO_HMF2`, `IONO_NMF2`, `IONO_FOE`) without changing the
forecast, and `spacewx_ionosphere_opt = 2` applies the storm-time
correction there too (plus its ratio `IONO_STORM`), from GFZ's ap with the
latest observed ap persisted past the start; hex's generic column seam
writes the same rows per cell (on one card, on same-host ranks and under
full-step local time stepping, word for word the same rows; the Joule row
too), hex's MPAS v8.4.2 suite route writes them per
cell from `--physics` (the aurora rows too), and streamed domains refuse both
for now. `woof spacewx aurora`
places the auroral oval (Starkov 1994 on the IGRF-14 dipole) on the GPU from
observed Kp, OMNI2 AL or the solar wind (NASA OMNI2 or NOAA SWPC real time,
through a Kp fit with test RMSE 0.73); `spacewx_aurora_opt = 1` writes that
oval (`AURORA_ZONE`, `AURORA_DIST`, `MAG_LAT`, `MAG_LT`) into every WRF-route
history frame from the start's Kp (on hex's generic column seam too, per
cell). `woof spacewx aurora --energy` adds the
precipitating electron and ion energy and number fluxes and the hemispheric
power of OVATION Prime 2010 (a port of NOAA's public-domain IDL code, which
reproduces its test outputs; the coefficients are fetched and pinned), and
the Knipp et al. 2004 Joule power from OMNI2's PC(N) and Dst. Against POES
TED electron flux over the 24-25 Oct 2011 storm, the per-pass correlation is
0.48-0.61 and the model reads about 2.5 times higher. `spacewx_aurora_opt =
2` adds OVATION's electron energy flux, mean energy and ion energy flux
(`AURORA_EFLUX`, `AURORA_EMEAN`, `AURORA_IFLUX`) to those history frames,
from the solar wind at the start, and `spacewx_aurora_opt = 3` also the
Knipp et al. 2004 northern Joule power (`JOULE_POWER`, GW; one number held
from OMNI2's PC(N) and Dst at the start, not a local heating rate).
`woof spacewx particles` turns the GOES
integral proton flux (OMNI2 or SWPC real time) into polar-cap ion-pair rates
and NOx/HOx production during solar proton events (Bethe stopping in air,
35 eV per ion pair). Against the CMIP7 rates, the ratio is 0.4-1.0 at 0.1-100
hPa. `spacewx_epp_opt = 1` adds that NO, OH and HO2 to RADM2 chemistry in
the polar caps, from the GOES flux at the start; on hex, the same keys in
the chemistry config's `wrf_chem` block do it on both routes, word for word
the WRF path's. With `--electron-energy-flux`
and `--electron-mean-energy` (OVATION's eflux and mean energy) the command
adds the auroral electrons' ion-pair rates and NOx (Fang et al. 2010). They
deposit above about 85 km, so they are a diagnostic, not a forecast source
([docs/spacewx.md](../spacewx.md)).

### WRF-Solar station rows

With a `tslist` and `solar_diagnostics = 1`,
WRF sets `process_time_series = 2` and each `.TS` row carries 36 more
values: the 26 solar diagnostics, `SWDOWN`, `SWDDNI`, `SWDDIF`, the
clear-sky `SWDOWNC`/`SWDDNIC`, and the five FARMS `*2` fields
(`share/wrf_timeseries.F`). `-999.0` is written where WRF writes MISSING.
The text matches gfortran's own formatted WRITE byte for byte. WRF 4.8.1
writes one 50-value line (the default); 4.7.1 and 4.8.0 wrap the 50th
value onto a line of its own, selected with
`WOOF_TSLIST_SOLAR_RECORD=wrf_471`. Needs an untiled domain and
`ra_sw_physics = 4`, 1 (Dudhia) or 2 (GSFC); for Dudhia and GSFC the
`SWDDNI`/`SWDDIF` are the radiation driver's Ruiz-Arias split, as in WRF,
and `SWDOWNC`/`SWDDNIC` are MISSING unless `swint_opt = 2`.

### Ruiz-Arias direct/diffuse split (Dudhia, GSFC)

WRF 4.8.1's radiation driver fills `SWDDIR`, `SWDDIF` and `SWDDNI` for a
shortwave scheme with no direct beam of its own from the empirical
Ruiz-Arias et al. (2010) diffuse fraction
(`module_radiation_driver.F:2882-2914`). The WRF route runs it on every
radiation call for Dudhia (`ra_sw_physics = 1`) and GSFC (2), and history
carries `SWDDIR`, `SWDDIF` and `SWDDNI` for both, as WRF writes them. It
also feeds `swint_opt = 1` (its fit is anchored on `SWDDIR`), tslist
`solar_diagnostics = 1`, and `[output] solar_sites`. Every other history
field and every prognostic word is unchanged; restart and streamed output
carry the three fields like RRTMG's. Urban runs (`sf_urban_physics > 0`)
do the same, as WRF does: the driver computes the split once and BEP+BEM
reads that `SWDDIR`/`SWDDIF` (`module_sf_noahdrv.F:1704` passes
`grid%swddir`/`grid%swddif` to `bep_bem`); SLUCM and BEP read `SWDOWN`
only. The urban coupler's own copy of the split now runs only where no
radiation call split the shortwave (no shortwave scheme, or a scheme outside
Dudhia/GSFC that hands over no beam). CLWRF's `SWNORM` statistics
(`output_diagnostics = 1`, HRRR's `module_diag_cl.F`) read the split's
`SWDDNI` on Dudhia and GSFC runs, as WRF's `grid%swddni` is the split there.
The expression lives in `woof/core/ruiz_arias.py`. Graded against WRF 4.8.1's own
statements, cut unchanged and built with WRF's GNU flags
(`tools/ruiz_arias_wrf481_oracle`): within a few float32 spacings of
`SWDOWN`, the backend's `exp`/`pow`/`asin` against glibc's. `swint_opt = 1` with
CAM, GFDL and the other non-RRTMG schemes stays refused.

### Station-file checks

A `tslist` row whose coordinate sits one column
left of WRF's fixed field (for example a three-letter prefix followed by
two spaces and a southern latitude) loses its sign in WRF's own `F7.3`
read, so the station lands in the wrong hemisphere, outside every domain,
and no `.TS` or profile file is ever written. The reader now refuses such
a row, naming the column, and a station a domain does not contain is
reported (a warning per domain) instead of skipped silently. Stricter than
WRF on purpose; an aligned file reads exactly as before.
In a nest tree, a station that no domain placed is also named in one warning
at the end of the run; it is never an error.

### How long a run takes (`woof estimate`)

Gives a low-high wall clock
for a configuration on this box, a card from a built-in table (24-96 GB cards
from sm_80 to sm_120, and Apple M-series) or a
`[runner]` TOML. It breaks the time into prepare, compile, model steps,
radiation, output, restart writes and DA. Each figure is labelled
measured, scaled by memory bandwidth, calibrated or substituted, and the
anchors are named runs with receipts. `--calibrate N` times N steps on
this box and remembers the result, and `woof go`'s forecast heartbeat now
shows an ETA ([docs/public/HARDWARE.md](HARDWARE.md#how-long-a-run-takes-woof-estimate)).

### Packing runs onto cards (`woof pack-plan`)

Takes one or more
configurations, or N copies of one, and a runner. It recommends runs
per card, MPS on or off, and the order, with every option's predicted
makespan against one run at a time and the `woof multi-run` /
`woof energy worker` command to run it. Every option goes through
multi-run's own admission (priced memory, margin, slot and CPU caps), so
it never recommends a packing admission would refuse. Contention comes
from measured rows: on a 48 GB sm_86 card, two to eight runs sharing the card
without MPS each ran 2.2-9.1x slower, so packing gains only start-up
overlap there. MPS options compete on their measured makespan like the
others ([docs/public/HARDWARE.md](HARDWARE.md#packing-runs-onto-cards-woof-pack-plan)).

- **NOMADS host.** NOAA moves NOMADS to `nomads.hpc.noaa.gov` from
  January 2027. woof asks that host first and, during the parallel period,
  asks `nomads.ncep.noaa.gov` once more when the new one will not connect
  or answers 404. `WOOF_NOMADS_HOST` names another host. The pacing,
  politeness caps and fetch ladders treat both names as one service. The
  Rust programs (`rw_fetch`, `rw_prepbufr` and the model URL tables) do the
  same: they build NOMADS URLs on that host, pace both names as one service,
  and ask the old host once when the new one will not connect or answers
  404. On macOS the pacing lock now holds: it used to read every lock as
  abandoned, because it looked for the holder in /proc, which macOS lacks.

## Licensing and opt-ins

The default build and the published wheels (`metal-woof`, `recast-woof`)
carry none of the following. Each is off until selected:

- **LGPL glibc 2.39 libm** (`WOOF_GLIBC239_LIBM64`, `WOOF_GLIBC239_TRIG64`):
  glibc's binary64 words on the GPU and host. It lifts some MALI,
  MPAS-Ocean and MPAS-Seaice RKIND 8 refusals, and E3SM's
  atmosphere-ocean flux.
- **glibc-computed TEMPO tables** (`WOOF_TEMPO_GLIBC_TABLES=<dir>`): the
  hrrrv5/RRFS route on macOS, where `tempo_table_compute` under Apple's
  libm gives other words and is refused by name. Make the directory on a
  Linux glibc host with `python tools/tempo_glibc_tables.py --out <dir>`
  and copy it over; each table file is keyed by the sha256 of its input and
  served byte for byte after its recorded digest is checked.
- **Native macOS maths** (`WOOF_MAC_NATIVE_LIBM=1`, macOS only): woof
  uses Apple's libm on the host and Metal's own maths on the GPU instead of
  refusing or emulating glibc/CUDA words, so results differ from CUDA's in
  their last bits. On the host the hrrrv5/RRFS TEMPO tables are computed
  with Apple's libm (3,785 of their words differ from glibc's), and the
  WRF TEMPO init keeps Apple's words instead of the shipped glibc fields.
  If `WOOF_TEMPO_GLIBC_TABLES` is also set, the glibc tables are used. On
  Metal, kernel headers that reproduce glibc's binary32 routines (`gfk_*`,
  MYNN's, Thompson-aerosol's, RRTMGP's and others) call Metal's `precise::`
  functions, and binary64 libm calls use the df64 libm in both numerics
  modes instead of the vendored correctly rounded libm. Binary64 `+ - * /`
  and `sqrt` keep their exact words. tgamma, lgamma, erf and erfc stay
  vendored. Exact mode (`--physics-mode exact`,
  `physics.mode = 'exact'`, `GPUWM_WRF_EXACT=1`) refuses the opt-in by
  name. Every run receipt with the opt-in on carries a `mac_native_libm`
  block, and every output file that has global attributes gets
  `woof_mac_native_libm = "not exact: native macOS libm"`. With the
  variable unset, nothing changes: a 15 min hrrrv5 forecast on Metal is
  word-identical to the one without this code. With it on, the forecast
  runs on a stock Mac (case of 44,262 cells, 3 km, fast numerics). Its
  RMS against CUDA matches the default Metal run's, because fast numerics
  already differs from CUDA's words:

  | RMS vs CUDA, 15 min | theta (K) | u (m/s) | qv (kg/kg) | t2m (K) | v10 (m/s) |
  |---|---|---|---|---|---|---|
  | Metal, opt-in on | 4.2e-3 | 3.0e-3 | 1.9e-6 | 4.2e-2 | 1.5e-2 |
  | Metal, default | 3.9e-3 | 2.8e-3 | 1.8e-6 | 4.3e-2 | 1.4e-2 |

  Metal build times (M3 Max, Metal function cache defeated):

  | Unit | Numerics | Default | Opt-in on |
  |---|---|---|---|---|
  | generated Noah tangent linear | strict | over 20 min | 34 s |
  | generated YSU adjoint | strict | 74 s | 8 s |
  | generated Noah tangent linear | fast | 34 s | 33 s |
  | cu_osas | fast | 8 s | 6 s |
  | gfs_radiation_inputs | fast | 5 s | 2 s |

  Translating 408 units takes about 9% less time, and the MSL is about 5%
  smaller.
- **NVIDIA-derived `powf`**: CUDA's transcription for Metal strict numerics.
  The default is WOOF's own correctly rounded `powf`.
- **NVIDIA-derived binary64 libm for adjoint units on Metal**
  (`WOOF_METAL_CUDA_LIBM=1`, source checkout only): woof.ad's derivative
  units (the regional adjoint's YSU, Noah and surface-layer tangent-linear
  and adjoint units, and kin) compute binary64 `exp`, `log`, `pow`, `tanh`,
  `expm1`, `atan` and `log10` with a transcription of CUDA's libdevice
  (`tools/cuda_libm64/`), generated from NVRTC's PTX, and with the
  reciprocal seeds an RTX A6000 measured. Their binary64 is then
  soft-float in either numerics mode, and their words are the A6000's: a
  Metal replay of CUDA-recorded YSU, Noah and surface-layer tangent-linear
  and adjoint steps gives CUDA's words in every array (the default gives
  libm-level differences; docs/adjoint.md, "On Metal"). Refused together
  with `WOOF_MAC_NATIVE_LIBM=1`. Receipts carry a `metal_cuda_libm` block.
- **WRF-Hydro** (`WOOF_ENABLE_WRF_HYDRO=1`), **NEMO**
  (`WOOF_ENABLE_NEMO=1`), **WRF-Chem PNNL** (`WOOF_ENABLE_WRFCHEM_PNNL=1`)
  SABER's **BUMP** readers (`WOOF_ENABLE_BUMP=1`, CeCILL-C) and **GOTM**
  (`WOOF_ENABLE_GOTM=1`, GNU GPL: the combined program is subject to the GPL if
  you pass it on to others), under `optional/`.
- **Noah-MP v5.0** (`optional/noahmp_v5`, UCAR's Noah-MP terms: neither it nor
  any work that contains it may be sold): the hex MPAS suite routes' port of
  MPAS v8.4.2's Noah-MP. It has no switch of its own: a run that selects
  `config_lsm_scheme='sf_noahmp'` and names the terms with
  `--licence-opt-in ucar-noahmp` (or `WOOF_HEX_LICENCE_OPT_IN=ucar-noahmp`)
  loads it in a source checkout. Without the opt-in the selection is refused
  by name, as before; on hex-cuda, a tree whose package does not carry the
  port yet refuses it by name too. The package holds UCAR's licence
  (byte for byte), its notices, the loader and the column port: a translator
  turns MPAS v8.4.2's physics_noahmp step (NoahmpDriverMain, 137 routines)
  into CUDA C++ that runs on CUDA and, through woof's translator, on Metal,
  and a gfortran oracle at the native library's flags grades it word for
  word (every config_noahmp_iopt_* value MPAS allows, one at a time, 12
  steps on x1.2562's 786 land columns: every word equal). On the hex MPAS
  v8.4.2 suite route (R2) it runs in the forecast with
  `config_lsm_backend='hex-cuda'`: MPAS's own glue (init_lsm_noahmp,
  driver_lsm_noahmp's lsm_noahmp_fromMPAS/toMPAS) is translated with it and
  NoahmpIOVarInitDefault and the NoahmpTable.TBL reader run on the host; it
  registers with the resident land-surface slot (and the derived sea-ice
  row) only when the opt-in loads the package. Every Noah-MP call of a
  2 h x1.2562 forecast, replayed through MPAS's own code compiled by
  gfortran at the native flags, leaves every NoahmpIO and pool word equal
  on CUDA and on Metal. MPAS's init refusals (iopt_soil = 4, crop,
  irrigation, tile drainage) stay. `config_urban_physics = .true.` runs as
  MPAS v8.4.2 runs it with Noah-MP (sf_urban_physics = 1: urban cells take
  the table's natural vegetation; MPAS couples no urban canopy model to
  Noah-MP), graded the same way on an x1.2562 start with 73 urban cells.
  On the RRFS fork route (`--physics-pin-set rrfs`, RRFSx/MPAS-Model
  1d6e370e) the same opt-in runs the fork's own Noah-MP (`rrfs.noahmp`): the
  translator reads the fork's tree, whose words differ from v8.4.2's in the
  2 m humidity output (Q2MXY is the mixing ratio of the 2 m specific
  humidity) and in toMPAS's copy of the snow/soil layer depths, and the
  fork's glue oracle grades it the same way. It is admitted where the
  fork row's resident glue runs Noah (rrfs_convection_permitting and
  rrfs_mesoscale_reference with `config_lsm_scheme='sf_noahmp'`), with the
  fork's Noah sea ice and surface diagnostics. On the default RRFS row
  (`--physics-pin-set rrfs-44c0849`) the fork's Noah-MP is v8.4.2's routine
  for routine (the translator checks it), and the opt-in admits hrrrv5 and
  its named variants with `--physics config_lsm_scheme=sf_noahmp --physics
  config_lsm_backend=hex-cuda` in sf_ruc's place (num_soil_layers = 4, a
  4-layer Noah-style start), with the fork's sf_noahmp sea ice (its
  driver_seaice is 1d6e370e's byte for byte) and surface diagnostics. Every
  Noah-MP call of a 1 h hrrrv5 x1.2562 forecast, replayed through the
  44c0849 tree's own glue and physics_noahmp compiled by gfortran at the
  native flags, leaves every word equal. Without the opt-in sf_noahmp there
  is refused by name, as before.
  With `--wrf-hydro` on the hex MPAS v8.4.2 suite route the same opt-in
  couples Noah-MP v5.0 to WRF-Hydro's routing as WRF couples its Noah-MP: the
  land-surface slot runs physics_noahmp's WRF_HYDRO side (translated with
  -DWRF_HYDRO; MPAS itself never builds it), takes the routing's ponded head
  and hands back the infiltration excess, soil drainage and tile drainage,
  graded word for word against that build of MPAS's own code. Without the
  package `--wrf-hydro` still couples Noah only.
  Correct mode (the default) applies two findings in the port's dynamic VIC
  runoff (`iopt_runsrf = 8`); exact mode keeps gfortran's words, and
  `--physics-correct-skip OB6,FQ37,FQ38` turns them off. OB6:
  RunoffSurfaceDynamicVic passes DepthYTmp to its first saturation-excess call
  before setting it, on both branches where the inflow exceeds the point
  infiltration capacity, and that call picks the iteration. Exact mode keeps
  the word gfortran's stack frame leaves there (+0, the previous call's value,
  or a NaN on later substeps). Correct mode starts it at the depth that fills
  the top layers to saturation, capped at the inflow, which is the value the
  sibling branch sets before the same call (+0 would make that call return 0
  for every cell). FQ37: iteration 3's infiltration excess raises
  1 - (inflow - saturation excess)/(max point capacity) to b+1, which is
  negative past the curve's domain. powf then gives a NaN, and the routine's
  final MIN turns it into "all inflow runs off". Correct mode floors the base
  at 0, which is the routine's own other branch at that point. FQ38: a soil
  substep can leave the top-layer moisture negative, and the infiltration
  capacity WaterDepthInit then raises a negative base to a fractional power;
  correct mode floors the moisture it is computed from at 0, the floor the
  routine itself sets after infiltrating (the WRF route's FQ31). With OB6 and
  FQ37 no NaN arises in dynamic VIC on the cases below, and FQ38 changes none
  of their words. On x1.2562 128-cell heavy-inflow
  cases (rain x10, or a WRF-Hydro ponded head; 20 steps), correct mode
  changes 30-74 of 128 cells. Summed surface runoff changes by -1.1 % to
  +0.3 %, and soil moisture by up to 0.08 m3/m3 in a cell. Every other option
  row (the 51-row matrix) keeps gfortran's words in both modes. The RRFS fork
  route declares no Noah-MP finding, so its correct mode keeps the fork's
  words.
- WRF routines that are not freely licensed come from your own WRF tree
  (`WOOF_WRF_SOURCE`).
- GEM-15 terrain is CC-BY-4.0 and needs its attribution.
- X1's ocean init uses ETOPO 2022 (NOAA NCEI, doi:10.25921/fd45-gt74, public
  domain) and HYCOM GOFS 3.1 (credit the HYCOM consortium); both are fetched
  to a cache, never shipped.
- Building footprints from Overture, Microsoft and OSM are ODbL-1.0 and
  are read only with `woof buildings --allow-odbl`; a derived buildings
  file must carry their attribution. The default building heights
  (national lidar under OGL v3.0, GEM-15 and GHSL under CC BY 4.0) are
  not ODbL.

## Install on a Mac

```bash
pip install metal-woof        # macOS 14 or newer on Apple silicon, Python 3.11+
```

**The version on PyPI today (1.1.6.573) cannot run forecasts that need the packaged tables** (radiation, Thompson
microphysics): it refuses its own `recast-woof-data` package. Until a newer version is on PyPI, run from a source checkout.

The `metal-woof` wheel carries the macOS builds of the Rust bridges and the
MLX stack, and selects the MLX backend on its own. The hex helper libraries
(host preparation and physics tables) are built from source on macOS. It installs the same
`woof` package and commands as `recast-woof`; install one or the other, not
both. From a checkout, `pixi run -e mlx ...` uses the same backend.

The two NVIDIA kernel packages `recast-woof` installs (`gpuwm-kernels` and `gpuwm-kernels-startup`, 180 MB) are left out
on the Mac, where nothing reads them. Some developer parity checks (`python -m woof.verify.ysu_oracle` and others) grade
against reference data in the first one: `pip install "metal-woof[verify]"` adds it.

It needs CMake and the Xcode command-line tools (`brew install cmake`,
`xcode-select --install`): woof builds a small Metal launcher on first use.

**What the wheel unpacks.** The Rust programs travel as one compressed archive.
The first command that needs one unpacks them all, about 105 MB, into
`~/.cache/woof/native/<checksum>` (under `$XDG_CACHE_HOME` when that is set).
Nothing is downloaded. `WOOF_NATIVE_DIR` names another folder, for example when
the home folder is full or cannot be written. Take a folder that only you, or an
administrator you trust, can write to: woof runs the programs it finds there. Each release that changes a
program unpacks its own set, and woof never deletes an older one: when no woof
is running, `rm -r ~/.cache/woof/native` removes them all, and the next command
unpacks the current set again.

**What it fetches on first use.** Programs that few runs need, such as those of
`woof scoreboard` and `woof tc-tracks`, are not in the wheel. The first command that
needs one fetches it from the fork's GitHub releases, with the licence texts, and
checks it against the checksum in the wheel. The wheel names the release: this
version's, or an earlier one's where the files have not changed since.
`woof fetch-bridges` fetches all of them, about 155 MB, for a machine that will be
offline, and `woof fetch-bridges --list` says which release each belongs to. The
files of a new version can appear a few minutes after the version itself. `rw_href` (`woof href`,
`woof sref`) is not among them: it needs an NVIDIA card.

**What it leaves out.** Compiled NVIDIA kernels, and the reference data that
`woof verify` and the parity checks grade against. No forecast on a Mac reads
them; a source checkout has them.

## Limitations of the MLX backend

The Metal backend is younger than the CUDA one and narrower. Before relying
on it:

- **Apple silicon only,** macOS 14 or newer, one GPU. Domain size is bounded
  by the Mac's unified memory. There is no multi-GPU or peer transport.
- **Double precision is emulated.** Apple GPUs have no fp64. Under strict
  numerics (`GPUWM_WRF_EXACT=1`) `double` is a bit-exact software binary64:
  correct to the last bit, much slower than native fp64, and slow to
  compile. Fast numerics (the default) keeps the same binary64 words and
  exact `+ - *`, division and square root, but computes CUDA's binary64
  libm (exp, log, pow, sin, ...) in df64, a pair of binary32 values: about
  2^-46 relative instead of correctly rounded, 20-150x faster, and units
  that call it compile up to 100x sooner (`docs/dev/mlx-backend.md`,
  "Binary64: soft-float and df64"). Units built on woof's own glibc ports
  keep them, and their words, in both modes (CLM lake still compiles 5.6x
  sooner, from the faster division and square root). The CuPy facade's own
  float64 arrays (`+ - * /`, square root, negation, comparisons and
  float32->float64 casts; narrowing stays on the host, as Metal flushes
  binary32 subnormal results) run in the same soft binary64 on the GPU, with
  NumPy's words (NaN payloads aside), instead of on the host (about 14x faster on a million
  values; `WOOF_METAL_F64_HOST=1` keeps the host route).
  A whole-array float64 `sum` of a C-contiguous array (`cp.sum`, `.sum()`,
  `cp.vdot`, and `x ** 2` as a square) also stays on the GPU (the WOOF-RDA
  fast DA's 2,058 float64 sums per cycle: 31 ms to about 2.7 ms each on an
  M3 Max; its first cycle's DA 156 s to 109 s). By default it is a two-pass
  block sum, the same words on every run but not NumPy's in the last bits;
  under `WOOF_DETERMINISTIC=1` (or exact or strict numerics) it is NumPy's
  pairwise order, word for word (3.6 ms). A whole-array float64
  `linalg.norm` takes the same device sum by default (33 to 7 ms on 44.6 M
  values) and NumPy's host norm under the switch. Axis sums, strided views,
  `dot` and other float64 reductions still run on the host.
- **The answers are not CUDA's bits everywhere.**
  - Metal never contracts a multiply-add, so where a CUDA result carries
    NVRTC's fused multiply-adds, Metal gives CUDA's `--fmad=false` words
    instead. Those families are pinned separately for Metal, each only after
    a launch-by-launch trace shows the difference is contraction.
  - Single-precision libm calls that are not woof's own glibc ports use
    Metal's `precise::` functions, a recorded vendor-libm difference.
  - Binary64 `acos` and `asin` (Noah-MP GFS, `noahmp_gfs`), and `cosh` and
    `sinh` (the tropical-cyclone spray and wave AD units `tc_spray`,
    `tc_waves`), are Rust libm 0.2.16 transcriptions in both numerics modes,
    graded against the Rust crate by `tools/vendor_libm64_grade.py`. Noah-MP GFS's saturation-pressure table
    (forward, TL/AD and the fast FP32 driver) is `gfs_funcphys.gpvs()`'s
    glibc words on every host, so it no longer depends on the host's libm.
  - The fast TEMPO v3.2.5 adjoint (`tempo325_ad_fast`) runs on Metal. On an
    Apple GPU it keeps its semi-Lagrangian tape in threadgroup memory, and its
    operators that touch the tape become named functions; its sub-step and
    transpose tests pass there as they do on CUDA.
  - woof.ad units that keep `RevVar` values in device memory (the samf
    twins and the GFS v17 sea-ice twin) build on Metal. The generated YSU
    adjoint translates but stays refused there until its Metal build is
    timed. Each thread's kernel-local tape lives in a per-thread device slot,
    because Metal cannot store a thread pointer in device memory.
  - NaN payloads can differ.
- **The first run compiles.** Every kernel unit is translated and compiled on
  first load. Pipelines are then kept on disk (`~/.cache/woof/metal-pipelines`),
  but a cold start can take minutes, and the largest units (CLM lake's step
  kernel, for one) about twenty.
- **The hex (MPAS) model runs on Metal by default** on an Apple GPU
  (`WOOF_HEX_METAL=0` opts out; on a virtual Mac it refuses). Its words differ from CUDA's where binary32 libm does (`precise::`
  against libdevice), so a forecast drifts about as far from CUDA as CUDA's
  own run does with contraction off. Within hex:
  - the MPAS v8.4.2 suite route (R2) runs end to end on a Mac (a new
    12 km geometry for 1 h took about 10 minutes of wall time), but some
    kernel units are refused by name: TEMPO on macOS (unless
    `WOOF_TEMPO_GLIBC_TABLES` is set) and Grell-Freitas
    `gfl_columns` on Metal. RRFS `mynnedmf_run_l1` (strict and its fast
    v6.1.1 units) compiles and runs on Metal;
  - RRFS smoke and dust (the default row's SMOKE 5d2c71e2 graph) runs on
    Metal. Its column graph solves each fire's plume rise in one lane there
    (CUDA uses a master lane and 32 level workers on a counted barrier,
    which Metal lacks), with the same arithmetic and loop order, and its
    unit is built with its device functions out of line (fully inlined,
    Metal's compiler gave wrong dust, deposition and visibility words and
    NaN). Under strict
    numerics every word of four driver calls on a 192-column tile with
    fires, plume rise, dust and deposition equals CUDA's
    (`components/hex/tests/test_rrfs_smoke_device_words_gpu.py`). The host
    backend takes the same single-lane routine; on the same tile its words
    equal CUDA's too (measured once; the test itself runs on CUDA and Metal);
  - the LTS executor's scalar kernels run without 64-bit atomics on Metal:
    the reserve census counts with two 32-bit atomics and a carry (the same
    words as CUDA), and the binary64 receipt sums are gathered per element
    and summed in a fixed order (deterministic on Metal; CUDA's atomic sums
    vary in the last bits from run to run). So `woof hex moving` and LTS
    regional runs work on an Apple GPU;
  - the dynamics subcycle runs eager, because the facade has no CUDA graphs;
  - the MPAS WSM6 unit of the water-budget gates (binary64) once had not
    finished its cold compile after 1 h 45 min; it now compiles cold in
    about 4 minutes, but its gates have not been re-run on Metal.
- **Virtual Macs are not supported.** GitHub's hosted macOS runners expose an
  "Apple Paravirtual device" that computes wrong answers (NaN) where an
  M-series GPU matches WRF, so CI runs the Metal parity gates only on real
  Apple GPUs.
- **Some checks do not run on Metal.** A few test helpers capture CUDA-only
  compiler output. They are reported as failing on Metal rather than skipped.

## Limitations of the host backend

- **It is slow.** On a 128×128×40 moist bubble it runs about 100× slower
  than a 48 GB sm_86 card. It is for checking results and for machines with no
  GPU, not for production forecasts.
- **Rerun CPU results made with Noah-MP, with nested domains or with
  `woof hydro`.** Noah-MP and the nests' boundary forcing were wrong here
  from `metal-v1.2.4.1`, and `woof hydro`'s river routing from
  `metal-v1.1.6.1`, until #1822. Each records a step as a graph and
  replays it, and on this backend a replay did nothing, without an error.
  Speed switches that replay a graph had the same fault. CUDA and Metal did
  not. After two minutes of a 3 km forecast with Noah-MP, 85 of 273 output
  fields were wrong (skin temperature by up to 3.9 K); with a 1 km nest, 52
  of the nest's 227. The same forecast with Noah and no nest was right.
  `woof run --wrfinput` itself stopped with an error here, so a command gave
  such output only with `WOOF_ASYNC_HISTORY=off` and, for RRTMG, strict
  numerics. The backend now
  records no graph: every step is launched directly, and code that asks for
  a recording is stopped by name.
- **The first run compiles.** Each unit is built once and then cached in
  `~/.cache/woof/host-kernels`.
- **The answers are CUDA's `--fmad=false` words, except for libm.** Nothing
  is contracted. libdevice calls (`expf`, `powf` …) become glibc's, and
  NaN payloads are x86's. Under strict numerics, a one-hour moist bubble is
  bit-identical to CUDA.
- **Not supported:** cooperative launches and grid sync, textures, `__half`
  arithmetic, and inline PTX outside woof's idioms. The
  hex lane is not measured on this backend.
