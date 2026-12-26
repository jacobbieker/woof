# Urban PM2.5, smoke and dust forecasting: gap analysis and plan

Request (2026-12-03): forecast PM2.5 and other aerosols with the urban setup,
so smoke and dust can be simulated in urban and other areas.

This file is the P0 deliverable: what woof already has, what an operational
urban PM2.5 / smoke / dust forecast still lacks, the gaps ranked by value over
effort, and the phased PRs. Everything new is opt-in; the corrected-default /
exact-mode quirk policy and the licence rules (no GPL; PNNL, LGPL and
NVIDIA-derived code only behind opt-ins; Numerical Recipes and ISORROPIA
bring-your-own-source) apply unchanged.

## 1. What exists (WRF route unless noted)

Most of the bulk-aerosol stack is already ported, word for word against
WRF-Chem v4.7.1 oracles where a WRF source exists. New P1 oracle lanes pin to
4.7.1 like the chem and AFWA lanes they extend (`module_diag_afwa.F` is byte-identical in
4.7.1 and 4.8.1, and the `emissions_driver.F` emiss_opt 6 block is unchanged,
moved to lines 1631-1653 in 4.8.1); they move with those lanes when the chem/AFWA oracles are re-pinned to
the 4.8.1 target.

| Area | What is there | Where |
|---|---|---|
| Sets | `gocart_simple` (chem_opt 300, 19 species), `gocart_lite` (15), `gocart_primary` (13: dust, sea salt, BC, OC; no oxidant key needed), `dust` (chem_opt 401), `smoke` (HRRR-Smoke / RRFS-SD smoke, tracer_opt 1), `sfire_smoke`(`_mixed`) (tracer_opt 3), `cams_aq` (O3, NO2, CO, SO2 carried), `radm2`, `radm2sorg` (chem_opt 1, 2: RADM2 + MADE/SORGAM modal aerosol) | `woof/data/chem/{sets,species}/`, process registry `woof/chem_table.py:CHEM_PROCESS_MODULES`, order `woof/core/chem_context.py:CHEM_STEP_ORDER` |
| Dust emission | GOCART (`dust_opt = 1`) and AFWA (`= 3`), bitwise vs WRF; erod/clayfrac/sandfrac statics (`woof fetch-geog --datasets chem-dust`) | `woof/core/chem_dust.py`, `tests/test_chem_{dust,afwa}_wrf471_parity.py` |
| Sea salt, carbon, sulfur | GOCART sea salt (`seas_opt = 1`), BC/OC ageing, GOCART SO2 -> SO4 with CAMS background oxidants | `chem_seasalt`, `chem_ageing`, `chem_sulfur` |
| Smoke | RAVE v2r0 hourly fire PM2.5 + FRP (`rave-3km`, `rave-13km`, public, NOAA; North-America coverage), Freitas plume rise every 60 min, GSL fire diurnal cycle (`fire_emission_mode`), HRRR/RAP native smoke as IC/BC | `chem_fire`, `chem_plumerise`, `docs/public/SMOKE-AND-AIR-QUALITY.md` |
| Wildfire coupling | SFIRE consumed fuel -> bulk `fire_smoke` (first layer or corrected Gaussian release); explicitly not PM2.5 | `chem_sfire`, `docs/public/sfire-smoke.md` |
| Anthropogenic | GOCART `emiss_opt = 6` arithmetic ported and held to WRF (`emission.inventory`, kernel `chem_inventory.cu`), but no frame provider serves it yet, so a GOCART run cannot use it (G1); EDGAR v8.1 AP 2022 annual frames + RADM2 speciation (`emission.radm2`, `woof/chem_inventory_frames.py`); download-free `synthetic-anthro` | `woof/core/chem_inventory.py`, `woof/data/chem/sources/edgar-v81.json` |
| Modal aerosol | MADE/SORGAM (RPMARES default, ISORROPIA BYO), SORGAM dry deposition, PM sums, IC/BC profiles, clean-room activation and optics | `docs/chem-coupled-aerosol-roadmap.md` |
| Deposition | GOCART aerosol dry deposition, settling, Wesely gas dry deposition, large-scale washout (`wetdep.ls`), smoke `aer_drydep_opt = 111` inside vertmx; SORGAM dry deposition | `chem_drydep_aerosol`, `chem_settling`, `chem_drydep_gas`, `chem_wetdep` |
| IC/BC | `cams-global` (ADS key), `cams-reanalysis` (EAC4), `merra2` (Earthdata login), `geos-fp`, `hrrr-native-smoke`, `rap-native-smoke`; RADM2/SORGAM background profiles | `woof/data/chem/sources/`, `docs/composition-sources.md` |
| Feedbacks | `aer_ra_feedback = 1` (GOCART optics or SORGAM -> RRTMG/RRTMGP), aerosol-aware Thompson (`aerosol_mp_coupling = "diagnose"`, mp 28) | `docs/chem-radiation-feedback.md` |
| Output | `PM2_5_DRY`, `PM10` (GOCART sums + smoke; SORGAM own sums), `DUST_SFC`, `SMOKE_SFC`, `SMOKE_COLUMN`, `EXTCOF55`, `AOD5502D`, emission/plume diagnostics, per-species mass ledger; renderer products `pm25_near_surface`, `aod_550`, `dust_near_surface`, `smoke_*` | `woof/data/chem/diagnostics/`, `woof/core/chem_outputs.py`, `woof/rustwx.py:CHEM_PRODUCT_ROWS` |
| Verification | AERONET V3 L2 AOD scorer (Rust matching); AirNow hourly ingest (`pm25_mass_concentration` etc.) with no scorer; the user's `bkr/obs/aeronet.icechunk` | `woof/aeronet_verify.py`, `woof/obs/aq_airnow.py`, `woof/obs/aq_table.py` |
| Nests | Every transported chem row is boundary-forced and fed back (`nest_fields.py`), moving nests carry chem | `woof/core/nest_fields.py`, `nest_relocation.py`, `tests/test_chem_nest_lifecycle.py` |
| Hex | dust, sea salt, inventory, Wesely, GOCART deposition/settling/ageing/optics, wetdep, fire + plume, RADM2/SORGAM ported per column; RRFS-SD (FENGSHA dust, coarse PM, RAVE) on the R3 native route, CUDA only | `woof/hex/chem_wrf.py:PORTED_PROCESSES` |
| Urban | SLUCM / BEP / BEP+BEM (`sf_urban_physics` 1-3), WUDAPT LCZ, `woof buildings` morphology, porous immersed obstacles for LES (`obstacle_opt = 1`) | `woof/core/urban_*.py`, `woof/core/obstacles.py`, `docs/urban-city-products.md` |

## 2. Gaps for an operational urban PM2.5 / smoke / dust forecast

| # | Gap | Evidence |
|---|---|---|
| G1 | **No anthropogenic emissions into the bulk (GOCART-family) aerosol.** The rows declare EDGAR BC/OC/SO2 entries but the door refuses `edgar-v81` for them ("no emission frame provider in this build can supply them"); `p25`/`p10` have no emission entry and no emission process. Urban PM2.5 from traffic, residential burning and industry is therefore absent unless one runs the full RADM2SORG chemistry. | `woof/config.py` validate_chem_config; `woof/data/chem/species/gocart.json`; SMOKE-AND-AIR-QUALITY "What it is not" |
| G2 | **No temporal profiles for anthropogenic emissions** (EDGAR annual mean only). Urban PM2.5 has strong diurnal (traffic) and weekly cycles. | user decision 2026-11-12: the annual mean is acceptable for now; `docs/public/SMOKE-AND-AIR-QUALITY.md` |
| G3 | **No visibility from aerosol.** AFWA visibility with any `chem_sets` is refused ("chemistry-to-AFWA carrier is not yet wired"); the kernel hard-codes the WRF_CHEM = 0 path (dust bins zero). No aerosol-extinction visibility for smoke/haze. | `woof/afwa_config.py`, `woof/core/kernels/afwa_diagnostics.cu:afwa_visibility` |
| G4 | **No ERA5/CAMS-style store names** for `PM2_5_DRY`, `PM10`, `DUST_SFC`, `SMOKE_SFC`, `SMOKE_COLUMN` (these five keep native names in Icechunk; `AOD5502D`, `AODTOT`, `ANGEXP2D` and `AFWA_VIS_DUST` are already mapped and stay as they are). | `woof/data/icechunk_names.json`, `tools/icechunk_names.py` |
| G5 | **No PM2.5 skill scoring.** AirNow is ingested but `pm25_mass_concentration` is not scored; no OpenAQ ingest. | `woof/verify/obs/contracts.py:SCORED_SURFACE_VARIABLES` |
| G6 | **Fire emissions outside North America.** RAVE is regional. No GFAS (CAMS, CC-BY-4.0, ADS key), GBBEPx (NOAA, public) or FIRMS-FRP-based source. A forecast over Europe, Asia, Africa or Australia has no satellite smoke source. | `woof/data/chem/sources/rave-*.json` |
| G7 | **Obstacle-resolving LES leaks scalars through buildings.** Advection through a blocked face vanishes with its velocity, but SGS diffusion of chem (and moist) scalars across solid faces is not masked, and emissions landing in solid cells are released inside buildings. | `woof/core/obstacles.py` docstring |
| G8 | **Chem in a PBL-free LES leaf is unproven.** `mixing.vertmx` refuses `bl_pbl_physics = 0` (correct: no `exch_h`), so every set that lists `mixing.vertmx` is refused in an LES nest; vertical SGS diffusion of chem under `km_opt` 2/3 exists in the dycore but no test exercises it for chem. Partial-depth (slab) nests refuse chem. | `woof/core/chem_vertmx.py:33`, `woof/core/partial_nest_run.py:256` |
| G9 | **No urban + chem test or recipe.** No test runs any chem set with `sf_urban_physics` 1-3 or `obstacle_opt = 1`; BEP/BEM require PBL 1/2/8/17, whose coexistence with the smoke/dust sets is untested. | `tests/test_urban_*`, `tests/test_obstacles*` |
| G10 | Smoke has no dry deposition or settling of its own except `aer_drydep_opt = 111`; no convective transport or convective wet scavenging of any species (`chem_conv_tr` refused with cumulus). | config.py chem door |
| G11 | No FENGSHA dust on the WRF route (exists natively on hex R3, CUDA only); `dust_opt = 4` (UoC) refused. | `woof/hex/mpasphys/rrfs/` |
| G12 | No nitrate/ammonium/SOA in the bulk path (only RADM2SORG has them); CMAQ aqueous (chem_opt 41) and MOSAIC (PNNL opt-in) not ported. | chem roadmap P10, P11 |
| G13 | Hex: `gocart_simple`/`gocart_lite` refused (oxidants not remapped); SFIRE smoke refused (no fire grid). (RRFS-SD is no longer refused on Metal: since 2026-11-09 its column graph takes a single-lane plume routine there, held to CUDA's words by `components/hex/tests/test_rrfs_smoke_device_words_gpu.py`.) | `woof/hex/chem_wrf.py` door refusals |
| G14 | Emission datasets with finer urban detail: CAMS-GLOB-ANT (0.1 deg, monthly, sectors; ECCAD registration, CC-BY-4.0), CAMS-REG-ANT (0.05 x 0.1 deg Europe; licence via ECCAD), national 1 km inventories under open-government licences. Not catalogued. | `woof/data/chem/sources/` |

## 3. Ranking (value for urban PM2.5/smoke/dust over effort)

| Rank | Gap | Value | Effort | Notes |
|---|---|---|---|---|
| 1 | G1 anthropogenic PM into GOCART | high | low-medium | Kernel (emiss_opt 6) and EDGAR frames exist; needs the provider seam, p25/p10 entries (unspeciated PM = PM2.5 - BC - 1.8 OC, since GOCART's PM sums count OC times `oc_mfac` = 1.8; coarse = PM10 - PM2.5, clipped at 0) and a key-free set |
| 2 | G3 visibility (AFWA dust carrier, word-exact) | medium-high | low-medium | `dustc = chem(k_start) * rho`, five bins, `module_diag_afwa.F:424-433`; the kernel takes no dust inputs today (it writes `vis_dust = 999999`), so the kernel signature, its three launchers, the dust-extinction arithmetic (lines 2075-2156) and a bitwise reference test are all new. Dust only: smoke and urban haze need an extinction-based visibility (below) |
| 3 | G4 store names | medium | low | hand rows in `tools/icechunk_names.py` |
| 4 | G7 + G8 + G9 urban/LES integration | high for street scale | medium | scalar wall mask, emission relocation, LES chem without vertmx, synthetic canyon case |
| 5 | G5 PM2.5 scoring | high (needed to claim skill) | medium | AirNow rows exist; OpenAQ v3 needs an API key; PurpleAir terms forbid redistribution |
| 6 | G2 temporal profiles | medium-high | low-medium | EDGAR temporal profiles (Crippa et al. 2020, CC-BY-4.0) or a documented generic traffic/residential profile |
| 7 | G6 global fire source | high outside North America | medium | GBBEPx (public) or GFAS (ADS key) row in the existing source contract; FRP for the Freitas plume |
| 8 | G14 urban-scale inventories | medium | low per dataset | data rows only; licences need a user decision |
| 9 | G11 FENGSHA on WRF | medium | medium | public RRFS-SD source; port from the GSL code as the smoke set did |
| 10 | G10 convective transport/scavenging | medium (coarse grids only) | high | grelldrvct |
| 11 | G13 hex gaps | medium | medium | P3 |
| 12 | G12 richer chemistry | medium | high | existing roadmap P10/P11 |

## 4. Phased PRs

**P0** (this file).

**P1 bulk urban PM option on the WRF route, CUDA + Metal, opt-in.**
- P1a *GOCART anthropogenic inventory* (G1): serve `emission.inventory` from the
  inventory frame provider (EDGAR v8.1 AP, `synthetic-anthro`); add the EDGAR
  PM2.5/PM10 frames and `p25`/`p10` entries; a key-free set `anthro_pm`
  (`p25`, `p10`) that combines with `gocart_primary` and `smoke`
  (`chem_sets = "gocart_primary,anthro_pm,smoke"` gives dust + sea salt +
  BC/OC + unspeciated anthropogenic PM + fire smoke with no credential).
  Tests: emission-rate units (a uniform flux F over dt adds exactly
  F dt / (rho dz) per level), ledger closure, positivity, frames
  bitwise between CUDA and Metal; the emiss_opt 6 arithmetic keeps its
  existing WRF oracle.
- P1b *visibility and names* (G3, G4): wire the five dust bins into the AFWA
  visibility kernel (word-exact `dustc`), lifting the refusal only for
  chem configurations that carry the five dust rows; configurations without
  them stay refused, so a smoke-only run never reports a visibility that
  silently ignores its aerosol. With dust rows present the product is WRF's
  (hydrometeors + dust, smoke not included), which the docs state, and add
  ERA5/CAMS-style store names for the chem diagnostics. `PM2_5_DRY` and
  `PM10` are 3-D model-level fields in ug m-3, while CAMS'
  `particulate_matter_2.5um` / `_10um` are single-level surface fields in
  kg m-3, so the 3-D fields get their own descriptive names and the CAMS names
  are kept for a surface (lowest model level) kg m-3 product only.
  `DUST_SFC`, `SMOKE_SFC`, `SMOKE_COLUMN` get descriptive names too.
  AFWA visibility stays dust-only as in WRF; visibility from smoke and urban
  haze (Koschmieder 3.912 / surface `EXTCOF55` plus the hydrometeor term) is
  a separate woof-defined product, listed under P4 until scheduled.
- P1c *PM2.5 scoring* (G5): a station scorer for `pm25_mass_concentration`
  and `pm10_mass_concentration` from any neutral AQ table (AirNow today,
  OpenAQ when keyed), nearest mass point within a distance limit, linear in
  time between bracketing frames, pair-weighted bias/MAE/RMSE, per-station
  and per-pair JSON, like `aeronet_verify`.

**P2 urban and LES integration** (G7-G9).
- Built as `obstacle_opt = 2` (`woof/core/obstacle_scalars.py`), not as
  a separate `obstacle_scalar_mask` key. It does not zero the SGS fluxes at
  walls. Instead, at the end of every chem step it returns each solid
  cell's chem (whether diffused in, advected in or emitted there) to the
  open face neighbours, with equal mixing-ratio increments. Cells inside a
  block return to the roof air. The ledger closes, with the move's rounding
  in `transport`. Tracer still crosses a wall within a step; flux masking
  inside the diffusion kernels is the stricter follow-up, if a comparison
  ever shows that the end-of-step return is not enough.
- Chem in a PBL-free LES leaf: sets whose only vertical transport is
  `mixing.vertmx` run there on resolved transport plus the dycore's SGS
  scalar diffusion (`km_opt` 2/3), with deposition as the lower boundary
  flux, instead of a refusal.
- A synthetic street-canyon verification case (analytic buildings, line
  source, passive PM row): mass conservation, positivity, no tracer in solid
  cells. Built as `obstacle_canyon.run_tracer` with the `tracer_test`
  rows. Still open: the canyon-to-roof concentration ratio against the
  published range for the aspect ratio, and runs with SLUCM/BEP parents and
  an obstacle LES nest (G9).

**P3 hex route.** Port P1a/P2 pieces that hex lacks (inventory frames on cell
centres exist; sulfur oxidants on the mesh for `gocart_simple`; RRFS-SD on
Metal), plus variable-resolution mesh variants of the test cases.

**P4 richer chemistry and sources.** Aerosol-extinction visibility (smoke
and haze, G3 remainder), G2 temporal profiles, G6 global fire
source, G11 FENGSHA, G14 urban inventories, then the roadmap's CMAQ aqueous
(P10) and the MOSAIC opt-in (P11); nitrate/ammonium for the bulk path via
SORGAM or a GOCART-2G-style scheme (licence check first).

## 5. User decisions wanted

1. Anthropogenic inventory for P1a: EDGAR v8.1 AP (CC-BY-4.0, annual, 0.1 deg,
   already pinned) is the default. Adding CAMS-GLOB-ANT or CAMS-REG-ANT needs
   an ECCAD account; national 1 km inventories need their licence checked
   per dataset.
2. OpenAQ needs a (free) API key; PurpleAir's terms allow neither
   redistribution nor commercial use without a licence, so it stays out
   unless the user has one.
3. Global fires (G6): GBBEPx (NOAA, no key) or GFAS (CAMS, ADS key).
4. Temporal profiles: EDGAR's published profiles (CC-BY-4.0) or a generic
   documented profile.

## 6. Round 2 (user decisions 2026-12-03)

The section 5 questions are answered:

1. Anthropogenic inventory: EDGAR (JRC, CC BY 4.0) is the default; CAMS-GLOB-ANT
   (and CAMS-REG-ANT over Europe) through ECCAD is an opt-in. ECCAD needs a
   registered account, read from the environment or the user's config only,
   never from the repository; a missing credential is refused by name.
2. OpenAQ: no API key; the archive route stays.
3. PurpleAir: its terms are acceptable for the user's use; add it as an
   observation source (data stays out of the repository).
4. Fire emissions: GBBEPx (NOAA, no account) is the default fire source,
   with a plume-rise treatment because it carries no injection height;
   GFAS (CAMS via the Atmosphere Data Store, injection heights, a long
   consistent archive) is the recommended opt-in.
5. Temporal profiles: yes, diurnal, day-of-week and (for annual
   inventories) monthly profiles by sector, in local time.

PRs, one item each: R2.1 EDGAR as the `anthro_pm` default (a source `role`
with `default_for_sets`, resolved into `chem_sources` by `RunConfig`) and a
footprint-mean remap for model cells larger than the inventory's; R2.2
CAMS-GLOB-ANT / CAMS-REG-ANT opt-in; R2.3 temporal profiles; R2.4 GBBEPx
reader with plume rise (default fire source); R2.5 GFAS opt-in with its
injection heights; R2.6 PurpleAir reader with the optional US EPA humidity
correction.
