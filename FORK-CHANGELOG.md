# Fork changelog

What this fork (README.md, "This fork") changes on top of the upstream
release it carries. It ships as `metal-woof`, versioned by its
`metal-vX.Y.Z.N` tag; CHANGELOG.md is upstream's record of `recast-woof`
releases and is kept as upstream wrote it.

## Unreleased

- Anelastic LES leaf: `woof run CONFIG.toml` with an `[anelastic]` table runs the leaf (grid, base state, physics,
  obstacles from a buildings product, tracers, checkpoints, restart). The compressible tables beside it, unknown keys
  and exact mode are refused by name. Building walls and roofs now take the compressible obstacles' log-law stress
  (`wall_z0`) instead of slipping freely. CUDA and Metal.
- Anelastic LES leaf, stage 5b (research tier): an idealised JU2003-style urban dispersion case
  (`woof.verify.cases.anelastic_ju2003`). It is NOT checked against the JU2003 field data, which this repository
  does not carry.
  - Setup: a block array of 30-150 m towers, a southerly wind and a street-level tracer release, against the same
    case without buildings.
  - The buildings dilute the plume 7-17x and widen it at the array's front.
  - The walls stay shut and the tracer mass is conserved to 3e-8.
- Anelastic LES leaf, stage 5a (research tier): resolved obstacles with walls that do not leak, and passive tracers.
  - The masked projection uses preconditioned conjugate gradients, with the DFT solver as the preconditioner. It
    converges in about 7 iterations and leaves the flux through a wall at exactly zero.
  - Tracers are transported and mixed like theta'. Checkpoints bind the obstacle mask.
  - CUDA and Metal.
- Anelastic LES leaf, stage 4 (research tier): a constant-Cd surface drag, and the dry CBL against the compressible
  leaf (`woof.verify.cases.anelastic_cbl`). On the em_les-shaped case the anelastic zi is within 4.5% of the
  compressible leaf's, peak var(w)/w*^2 within 10%, and mixed-layer theta within 0.01 K. CUDA and Metal.
- Anelastic LES leaf, stage 3 (research tier): the Taylor-Green vortex and restarts.
  - Taylor-Green holds its shape to 4e-7 and decays at the discrete viscous rate to 2e-6. Inviscid, its energy is
    kept to 2e-6.
  - Checkpoints (`save` / `load`) resume to the unbroken run's words and refuse other settings by name.
  - A constant `viscosity` option is added for verification. CUDA and Metal.
- Anelastic LES leaf, stage 2 (research tier): the dry Lipps-Hemler dynamics, `woof.core.anelastic.leaf`.
  - RK3 with a projection every stage; flux-form 5th/3rd-order upwind advection; buoyancy; Smagorinsky-Lilly
    mixing; a surface heat flux.
  - It takes its own opt-in settings (`AnelasticConfig`), and exact mode refuses it by name.
  - A warm bubble rises, holding the constraint at rounding and conserving its heat. CUDA and Metal.
- Anelastic LES leaf (research tier, in progress): the pressure-Poisson solver `woof.core.anelastic.poisson`.
  - It solves `div(rho0 grad pi)` on the periodic C-grid with a DFT in x and y and a tridiagonal solve in z.
  - The projection leaves `div(rho0 u)` at rounding, and the solver is second order against an analytic solution.
  - CUDA and Metal run the same array code. No run option uses it yet.
- hex: the `--obstacle-heat-opt 2` facets take shortwave and longwave on the WOOF-physics route.
  - Rays are marched over the Voronoi cells for obstacle shadows and for the sky and ground view factors.
  - The sun is WRF's solar geometry per column. SWDDIR, SWDDIF, ALBEDO, GLW, TSK and EMISS come from the physics
    seam's driver.
  - The kernel's rays match a float64 host march everywhere on the test sphere.
  - CUDA and Metal.
- hex: `--obstacle-heat-opt 2` runs the facet energy balance on the Voronoi mesh (both routes; correct mode, exact
  mode refuses it by name). Each heated surface gets a slab with a live temperature, the Louis wall function and
  conduction to indoor air (`--obstacle-indoor-temperature`, `--obstacle-wall-material`, `--obstacle-roof-material`).
  Facet records ride the checkpoints keyed by face. The air gains what the facets give up. Radiation on hex facets
  follows. CUDA and Metal (`obstacle_facet_heat_mesh`).
- IFS gravity-wave drag: new opt-in `ifs_gwd = 1` (default 0, WRF route) runs OpenIFS CY48R1.1's Lott-Miller
  subgrid-orography drag and Warner-McIntyre-Scinocca non-orographic drag (woof.core.ifs_gwd, word for word against
  OpenIFS) after the PBL scheme. Preparation adds the four IFS subgrid-orography fields from the 30" terrain. Not
  with `gwd_opt`; no checkpoints with it on; the hex routes do not offer it yet. Off (the default) is byte-identical.
- Resolved obstacles, `obstacle_heat_opt = 2`: the facet energy balance runs on split grids (`[devices]` slabs and
  streamed tiles), no longer refused. Each window keys its facets as the domain does and marches their rays over the
  whole domain's solid mask and heights. Split checkpoints gather the owned records by face and a split resume hands
  them back. The sun is now evaluated per column. Split equals one card word for word, including across a split
  checkpoint and resume. CUDA and Metal.
- Resolved obstacles, `obstacle_heat_opt = 2`: the facets exchange longwave with the sky (GLW) and the ground (TSK,
  EMISS) through their view factors, the emission linearised implicitly; the walls a facet sees are taken at its
  own temperature. An insulated slab settles at the radiative equilibrium to 1e-5 K. CUDA and Metal.
- Resolved obstacles, `obstacle_heat_opt = 2`: the facets absorb shortwave. That is the radiation driver's direct
  beam (SWDDIR, WRF's sun at the domain centre) on facets lit by a ray marched over the obstacle mask, plus the diffuse
  SWDDIF times each facet's sky view factor and the ground's reflection times its ground view factor (512
  cosine-weighted rays per facet at attach). Shadows match exact ray-box geometry; view factors match the analytic
  cube and 2-D canyon. Off, nothing changes. CUDA and Metal.
- Resolved obstacles run on split grids: `obstacle_opt = 1` or `2`, with `obstacle_heat_opt` and
  `obstacle_diffusion_opt`, are no longer refused on `[devices]` (multi-card) or `[tiles]` (streamed) runs. Each
  slab or tile builds its obstacle faces and masks from the domain's buildings product and boundary ring cropped to
  its window, so a building across a seam is kept and one in the domain's boundary ring is dropped, as in the
  one-card run. Split runs write the one-card words (1x2, 2x2 and 2x1 slabs and streamed tiles, on one card).
  Without obstacles nothing changes. `obstacle_heat_opt = 2` (facets with live temperatures) stays refused by name
  on split runs: no slab store or split checkpoint carries its facet state yet.
- Resolved obstacles: new opt-in `obstacle_heat_opt = 2` (woof's own, WRF route, correct mode; exact mode and the
  hex mesh refuse it by name) gives every resolved facade and roof a live temperature: a skin and a four-layer slab
  per surface (`obstacle_wall_material`, `obstacle_roof_material`: concrete, brick, stone, asphalt, wood), the Louis
  wall function on the air side, conduction to indoor air at `obstacle_indoor_temperature`, and checkpoint records
  keyed by face. The slabs match the analytic slab and store exactly what their surfaces take; in the heated canyon
  the air gains what the facets give up. Shortwave and longwave coupling follow. Off, nothing changes. CUDA and
  Metal (new unit `kernels/obstacle_facets.cu`).
- LES nests: `box_perturbation` (opt-in, per domain): random theta forcing in boxes inside every chosen face of a
  nest child, after DeLeon et al. (2018) and Ma & Senocak (2023), as ERF's box perturbation (BSD-3). `"source"`
  forces the theta tendency, `"direct"` theta itself; layers and offset per face, box size and depth from the parent
  PBLH or set, buoyant amplitude (Eq. 8) or the pseudo-gravity option. WRF route, CUDA, Metal and CPU. Off (the
  default) is byte-identical.
- RCON (`mp_physics = 29`) is listed under correct-mode finding FQ26 (`thompson_warm_rime_to_rain`): it carries
  Thompson's warm-rime branch and is repaired by its own twin, which charges cloud water rimed at or above 0 C its
  heat of fusion. `--physics-correct-skip FQ26` (or the key set false) now leaves that twin out, as exact mode does.
  Default and exact-mode RCON results are unchanged. RCON stays refused on Metal.
- Resolved obstacles: new opt-in `obstacle_diffusion_opt = 1` (woof's own, default 0, per domain, WRF route) closes
  the LES closure's sub-grid scalar fluxes (theta, moisture, TKE, chem) at every face of a solid obstacle cell,
  horizontally and vertically, under `diff_opt = 2`, `km_opt = 2` or `3`, `bl_pbl_physics = 0`. Before, a
  building's cells exchanged heat and moisture with the street by diffusion through the walls. In still air beside a
  building 1 K warmer than the air, the open air's theta gain over 5 s falls from 245 to 223 K kg (the diffusion
  share; the rest is the dynamics'). Off, or
  with no solid cell, runs step to the same words. CUDA and Metal (new unit `kernels/obstacle_diffusion.cu`).
- Nesting: new opt-in `nest_loglaw_fill = 1` (woof's own, default 0, set on a child with its own `eta_levels`). The
  u and v the parent hands the child's lateral boundaries keep the flux the vertical interpolation put through the
  child's layers inside the parent's first layer, and share it by each layer's mean of `ln(1 + z/z0)`
  (`nest_loglaw_z0`, default 0.1 m), the method of ERF's `erf.cf_loglaw_fill` (BSD-3-Clause, NOTICE). Against an
  exact log profile the child's first-cell error at the boundary falls from 4-39 % to 0.5-1.3 % (refinement 2 to 5,
  z0 0.03 to 1 m). CUDA, Metal and host give the same words. Defaults are unchanged.
- `urban_scale_opt` (per domain, opt-in): one building map at every scale. `1` is a per-domain rule: above
  `urban_scale_dx_m` (default and maximum 500 m) a domain's buildings belong to the canopy scheme alone
  (`urban_param_file`, no obstacles). At or below it they belong to the obstacles alone, and the canopy scheme gets
  `FRC_URB2D = 0` on every column where the obstacle product has a building. `2` runs both halves of one
  `woof buildings --split-resolved` pair on a domain, with `FRC_URB2D = 0` where every building is resolved and
  the sub-grid morphology elsewhere. Pair ids and roles are checked. Both limits equal the single-scheme runs word
  for word (`tests/test_urban_scale.py`, CUDA and Metal). Off, no new code runs.
- `woof buildings --split-resolved N --subgrid-output NC` (opt-in): one building map for the grey zone. The
  product is split building by building (edge-joined blocks of building pixels). Blocks at least N grid spacings
  across go to `--output` (`obstacle_file`), and the rest go to `--subgrid-output` (`urban_param_file`). Each
  building pixel lands in exactly one product. Both receipts carry the split and its drag and heat budget (plan,
  wall and frontal area, and volume: whole, resolved, sub-grid and closure), and a budget that does not close is
  refused. With nothing resolved, or everything, the products are the unsplit product word for word. Tests:
  `tests/test_building_split.py` (closure, limits, connectivity, and a 50-500 m drag ladder). Without the flag
  nothing changes.
- `woof var`: a device tier's CG products keep the device route when a term has a VarBC control block. Before, any
  block sent each iteration to the host: the TL and residual, the whole control vector in the adjoint, and the
  whole gradient for the block's `grad Jp`. VarBC's TL (`da_varbc_tl`), adjoint (`da_varbc_adj`) and `grad Jp` (every
  `jp_form`) now run as device kernels (`woof/da/var/radiance_device.py`). Each of the host's serial sums runs in one
  thread, in the host's order, without contraction, so the words are the reference tier's. On the oracle tier, with
  400,000 radiances, 80 VarBC controls and 999,000 U controls, a Hessian product took 942.5 ms and now takes 37.1 ms
  on an RTX 3070. A CG iteration took 996.1 ms and now takes 63.7 ms. The 20-iteration `xhat` and `J` are the same
  words as before. On Metal's unified memory the change is small: a CG iteration took 142.5 ms and now takes 132.1 ms.
  Tests: `tests/test_var_varbc.py` (device block against the host, oracle against the reference for each `jp_form`).
  No default result changes.

- `woof buildings` heights no longer default to GEM-15 alone. The default (`--heights auto`) reads only sources that
  are not ODbL: national lidar where published (Scottish Public Sector LiDAR from the AWS Open Data bucket, and the
  Environment Agency LIDAR Composite 1 m last-return DSM/DTM over England; both Open Government Licence v3.0), then
  GEM-15 (CC BY 4.0), then GHSL GHS-BUILT-H/GHS-BUILT-S R2023A (CC BY 4.0). Each source fills only the pixels the one
  before it left unknown. `--heights` takes one source alone (`gem15` gives the previous default), `--heights 3dbag`
  reads the Netherlands' 3DBAG footprints with heights (CC BY 4.0), and `--ndsm DSM,DTM[:SOURCE]` adds your own
  surface and terrain models (for example from USGS 3DEP) first. Overture, Microsoft and OSM footprints (ODbL 1.0) are
  now read only with `--allow-odbl`; without it `woof buildings` refuses and names the attribution. Default building
  products change where national lidar is published or GEM-15 has holes (over Edinburgh's Old Town at 50 m, the plan
  area fraction goes from 0.73 to 0.46 and the median cell height from 7.9 m to 11.8 m). No model numerics change.

- New correction `kf_convective_snow_ratio` (correct-mode FQ27, default on; off in exact mode). Kain-Fritsch
  (`cu_physics = 1`, `10`, `11`) makes frozen precipitation and, unless its downdraft melts it (cloud base below the
  melting level), it reaches the ground frozen in KF's own heat budget; WRF still hands it to Noah as rain, because
  Noah types all of `RAINBL` with the microphysics' snow ratio. Noah (`sf_surface_physics = 2`) now reads the frozen
  share of all of `RAINBL`, KF's own share weighted by its rain; the `SR` history field stays the microphysics'.
  Default results change for KF runs under Noah where cold convection rains. Exact mode stays WRF's, word for word.
- RADM2/RADM2SORG: `bio_emiss_opt = 2` (WRF-Chem's BEIS 3.1.4 biogenic emissions, opt-in) on the WRF route, from the
  optional WRF-Chem package (`WOOF_ENABLE_WRFCHEM_PNNL=1`; its `getpar` is MCNC-copyright SMOKE code). Word for word
  against WRF v4.8.1 `module_bioemi_beis314.F` and `add_biogenics`. Reads the user's `wrfbiochemi_d<nn>` reference
  emissions named by `bio_emiss_input`. Defaults are unchanged.
- RADM2/RADM2SORG: `bio_emiss_opt = 3` (WRF-Chem's MEGAN v2.04 biogenic emissions, opt-in) on the WRF route, word
  for word against WRF v4.8.1 `module_bioemi_megan2.F` and `add_biogenics`. It reads the user's `wrfbiochemi_d<nn>`
  file (from `bio_emiss.exe`) named by the new `bio_emiss_input`; WOOF neither ships nor fetches the data. The hex
  route refuses it by name. Defaults are unchanged.
- WRF-Chem `dmsemis_opt = 1` (opt-in): GOCART DMS ocean emission from WRF v4.8.1's public-domain
  `module_gocart_dmsemis.F`, word for word against a WRF v4.8.1 oracle (6 cases: land and water, all three
  transfer-velocity bands, the 12 m layer-wind switch, fractional time step). WRF route and hex `wrf_chem`, CUDA,
  Metal and CPU. Seawater DMS from the user's `wrf-gocart-bg` file (WRF-Chem's route) or the Wang et al. (2020)
  climatology (CC BY 4.0, fetched once, sha256-pinned). Writes `DMS_0`. No default changes.
- CPU backend: a tiled run that keeps its state in host memory starts; before, it stopped with "cupy.alloc_pinned_memory
  returned unpinned memory".
- WOOF-RDA: the table of hills around each WSR-88D now holds the 16 sites outside the lower 48 (Alaska, Hawaii,
  Puerto Rico, Guam, Korea, Okinawa). Gates behind a ridge there could be read as clear air or as rain that is too weak;
  they are now left out, as in the lower 48. Made with upstream's script from the same public-domain ground (GMTED2010).
  Runs inside the lower 48 do not change. `WOOF_RDA_OUTLYING_HILLS=0` gives the earlier behaviour.
- metal-woof: what `woof` prints names `metal-woof` where it says what to install; before, about sixty messages outside
  `woof doctor` sent a Mac to `recast-woof`. The hint to build a missing program clones this repository.
- metal-woof: 15 data sets that rarely change (18 MB of the wheel) can move into a package of their own, `metal-woof-data`,
  so that an update downloads less. Nothing changes until that package is on PyPI and recorded in the tree.
- The hourly maxima (`nwp_diagnostics = 1`) no longer divide by zero under strict numerics when a script builds a `RunConfig`
  with history under a minute and does not validate it. Configured runs refuse such an interval, as before.
- Fixed on the CPU backend (`WOOF_BACKEND=host`): a GPU kernel named like an old C library function (`advance`, as in the
  storm-surge solver, or `step`) called that function instead and could hang, and MYNN 4.8.0
  (`bl_mynn_version = "wrf_480"`) did not compile with clang. Where `nvcc` is installed, MYNN 4.7.1 and 4.8.0 now build for
  the CPU instead of asking `nvcc` for a card image. Cards are not affected.
- A run without a boundary-layer scheme says which settings it cannot use, with their values. Terrain drag (`gwd_opt`,
  `topo_wind`) was turned off without a word on LES nests, `woof downscale` LES children and LES energy tiles; the refusals
  of `gwd_opt`, `shcu_physics = 3` and `5` name the way out, and `woof hex` names `config_gwdo_scheme`. Results are unchanged.
- MPAS-Seaice's column thermodynamics (BL99), delta-Eddington shortwave and ocean mixed layer run in correct mode
  without the LGPL maths opt-in: `sin`, `cos`, `atan` and `asin` are then the correctly rounded functions (MIT), each
  within one unit in the last place of glibc's. Until now these parts refused to run without
  `WOOF_GLIBC239_LIBM64=1`. With it set, and in exact mode (which still needs it), every word is as before.
- New command `woof hex mesh-export`: writes a hex mesh's cells as a SCRIP grid file or an ESMF unstructured mesh file,
  for regridding tools. `woof hex cull --region` also takes a `channel` row, the band between two parallels round the
  whole globe.
- WOOF-DA nested free forecasts: the child starts with the water on its parent's leaves and the thickness of its parent's
  sea ice (ice under 0.1 m starts at 0.1 m, as at every start). Before, its leaves were dry and all its ice had one thickness (1 m in the north, 0.5 m in the south). **Default results change for these children** where the
  parent has wet leaves or sea ice. The parent, a child restored from a checkpoint, and strict and exact runs are as
  before; `WOOF_SEA_ICE_THICKNESS=hemisphere` starts the ice as before; the leaf water has no switch.
- Fixed: the CPU backend (`WOOF_BACKEND=host`) crashed Python in TEMPO's fused columns (`ARWEN_PLUS=1`, and the regional
  dry-column skip). Its warp shuffles and votes ignored the mask that says which threads take part. Cards are not affected.
- A spawned (waiting) nest can be born streamed (`[tiles]`): its initial state is built tile by tile, so a nest that
  does not fit on the card as one piece can still be born on it. Before, such a run was refused.
- Tiled forecasts: the automatic tile choice no longer goes over its card-memory allowance. The price of a tile fell
  where its state passes 256 MiB, because the batched species planes are left out there, and the search took a price that
  never falls for granted. It could choose a smaller tile that cost more than allowed (up to 126 MiB more on a 49-level
  Thompson forecast with two buffers). Results do not depend on the tile.
- Fixed: several threads of one process could stop a run with a `KeyError`, `RuntimeError` or `IndexError` in six small
  shared caches (hex pointer tables, urban classes, inland and water labels, emission regridding plans, pinned slabs),
  and a hex run on Metal with a `ValueError` while kernels compile. Results are the same.
- The rounding audit (`tools/cuda_rounding_check.py`) gives the same hashes on Python 3.15 as on 3.11 to 3.14.
- Fixed: exact mode (`GPUWM_WRF_EXACT=1`) on RTX 30 and RTX A cards (sm_86) could set numbers below 1.2e-38 to zero,
  which WRF keeps. 51 of the prebuilt kernel images for these cards were built with that setting. It concerns the
  releases that load them: `metal-v1.2.7.19` up to 1.2.9, and from `metal-v1.2.13.1`. Upstream's own kernel package holds
  two such kernels for newer cards. No such image is used any more. Other runs are not affected.
- `metal-woof` on PyPI again, up to once a day, and under PyPI's file limit: the Mac wheel leaves out NVIDIA-only files
  and the reference data of `woof verify`, and carries its Rust programs as one archive, unpacked on first use into
  `~/.cache/woof/native` (about 105 MB; `WOOF_NATIVE_DIR` names another folder). The last version published before,
  1.1.6.573, refuses its own data tables and cannot run most forecasts.
- On a Mac, `woof hex doctor` checks the Apple GPU. It said "NOT READY" for want of CUDA's CuPy on installs that ran
  hex forecasts. The install lines of `woof doctor` and `woof hex doctor` name `metal-woof`, not `recast-woof`.
- `metal-woof` no longer installs `gpuwm-kernels` and `gpuwm-kernels-startup`, 180 MB of NVIDIA kernels that a Mac never
  reads. Parity checks that need the reference data in the first one ask for `pip install "metal-woof[verify]"`.
- `metal-woof` fetches the programs its wheel does not carry on first use, from the fork's GitHub releases, and
  checks them against the checksums in the wheel. Before, they had to be built from source on a Mac.
- NOTICE names the code of others inside PROJ 9.7.1 (GeographicLib, JSON for Modern C++, LRUCache11; texts in
  `licenses/HYDRO-PROJ-BUNDLED.txt`) and the port of NOAA-OWP/cfe in the hydro start-up. Earlier releases lacked both.
- `woof go` and `woof doctor` on a Mac say when CMake or the Xcode command-line tools are missing.
- New correction `morrison_aero_vapour_limit` (correct-mode FQ25, default on; off in exact mode). In air near 160 K,
  WRF's aerosol-aware Morrison (`mp_physics = 40`) can form more ice in one step than the cell has vapour, and leaves
  the vapour negative. The new ice and its heat are now scaled to the vapour there, so water and energy still balance.
  Columns whose processes never take more vapour than there is, and whose vapour does not arrive negative, keep every word.
- New correction `temf_calm_exchange_floor` (correct-mode FQ24, default on; off in exact mode). In still air WRF's
  TEMF surface layer (`sf_sfclay_physics = 10`) gives zero exchange coefficients on the first step, and the land surface
  then returns NaN. The coefficients now use the scheme's own 0.01 m/s floor, which WRF applies only to the value it
  carries to the next step. Points whose velocity scale is above the floor keep every word.
- Known fault (correct-mode FQ43), in every release of this fork since 28 November 2026 (350a63746) and in this one:
  in a regional forecast on the WRF route with `mu_relax_generation = "wrf_481"`, air in and near the lateral
  relaxation zone gets a wrong temperature. The mass that the boundary adds there (WRF 4.8.1's form) brings no heat.
  In a test with air of one potential temperature the error is 0.03 to 0.24 K after ten steps; its size in a real
  forecast has not been measured.
  - Affected, because they take that value by default: `woof go` and our own preparation from global or HRRR data,
    met_em files, `woof import` without `--wrf-version` (or with 3, 4, 4.8.1 or later), and wrfinput files whose title
    names WRF 4.8.1 or later, WRF 3, or no readable release.
  - Not affected, unless you set `"wrf_481"` yourself: wrfinput files whose title names WRF 4.0 to 4.8.0 (4.7.1 for
    example), and runs continued from a checkpoint written before 28 November.
  - **Until the fix, which follows in the next pull request, set `mu_relax_generation = "wrf_471"`** in the TOML, or
    `--scheme mu_relax_generation=wrf_471` with WRF input files. The word-exact dynamics (`GPUWM_WRF_EXACT=1`) do not
    have the fault; `--physics-mode exact` alone does.
- In a default run, an ensemble member computed in a batch no longer equals the same member run alone bit for bit.
  A single run now also takes a fast kernel for pressure and density (`GPUWM_DYCORE_FAST_SLOW`, on by default since
  WOOF 1.2.13), which the batch does not have yet; the fast mixing kernel already differed before this release.
  One evaluation differs by a few last bits: at most 0.031 Pa in the pressure, and at most 2.8e-7 of the field's
  largest value in the mixing. Strict numerics keep them equal; so do `GPUWM_DYCORE_FAST_SLOW=0` and
  `GPUWM_DYCORE_FAST_DEFORMATION=0` together in fast numerics, for these two parts.
- With `GPUWM_WRF_EXACT=1`, members computed in a batch do not equal the same members run alone when the boundaries
  are prescribed and the sixth-order filter (`diff_6th_opt`) is on: in the test's columns the horizontal mixing of
  the wind differs in 495 words, by about 0.3 % in the cells looked at. This is not rounding, and earlier releases
  have it too. The cause is not known yet; run members one at a time in that mode.
- Metal: `woof go` starts from an installed `metal-woof` wheel. A wheel built from any release from
  `metal-v1.2.10.1` until this one refuses its own libraries at start-up on a Mac. No wheel on PyPI has the fault
  (the newest there is 1.1.6.573), and running from a source checkout is not affected.
- An older correct-mode checkpoint of the hex column route resumes again with `--restart-other-build`, one card or
  several. Since `gf_thin_layer_downdraft` was added it was refused, whichever cumulus scheme it ran.
- Upstream WOOF 1.2.12 and 1.2.13 (gpuwm 3.1.0, gpuwm-hex 0.8.0). **Default results change for every forecast and
  every WOOF-RDA analysis**: about 70 new repairs of WRF's and MPAS's physics, starts and boundaries, 32-bit kernels
  on the hex route, and an open model top on the WRF route (`top_lid = false`). Exact mode takes none of the repairs.
  - **Prepare again:** a start prepared by an earlier release is refused before any long work, and the message names
    the command. A one-domain checkpoint of the WRF route may continue under fast numerics; a strict or nested one
    continues only in the release that wrote it. Finish a running campaign on its present release.
    A hex checkpoint written by several cards (`woof hex forecast` on two or more cards with WOOF's column physics)
    before 1.2.13 is refused, also with `--restart-other-build`: finish the run with the older version, or start the
    forecast again. One-card checkpoints continue with `--restart-other-build`.
  - **Changed settings, and the value that goes back** (a file that states the key keeps its value):
    - open model top, `top_lid = false`: `top_lid = true`;
    - the sun of the almanac, `solar_generation = "almanac"` (strict numerics and exact runs keep WRF's):
      `solar_generation = "wrf_480"`;
    - every station of a `tslist` file, `max_ts_locs = -1`: `max_ts_locs = 5`, WRF's own limit;
    - a surface-aware vertical interpolation of the start, `vinterp_ground_floor = true` (strict numerics and exact
      runs keep real.exe's): `vinterp_ground_floor = false`, then prepare again;
    - two changes of the start's water on the WRF route have no key; strict numerics and exact runs keep the old way.
      HRRR's own soil water, which a RUC start over the United States takes, now crosses to a cell of another soil as
      wetness, not as volume. And the water HRRR, GFS and others have on the leaves is taken over, where starts had dry leaves.
      On the HRRR suite over Kansas (12 km, GFS start, 18 to 21 UTC in November) the first raises the evaporation by
      4 W/m2 after one hour and after three, and lowers the sensible heat by 3; the second moves both by about 1;
    - every `woof hex forecast` in fast numerics takes the 32-bit fast path, which only `gfs_v17` took before, and with
      it the engine's one-kernel radiation: `--fast off`, or `WOOF_HEX_FAST_DEFAULT=0` in the environment. Strict numerics never take it. A checkpoint
      keeps what its run had, and the resumed run says so (`--fast on` changes over);
      A default fast hex run gets not only faster arithmetic but also the engine's repairs for Thompson, MYNN and RUC,
      which hex runs did not have before, and `--fast off` takes both away. (Suites on the engine's own schemes, such
      as `arwen_thompson_column`; MPAS's suites do not use those.) An older run that is continued keeps its old physics;
      One repair moves such a run most: `WOOF_ICE_SIZE`, the size radiation takes for cloud ice and snow. On the same
      three hours of storms with `arwen_thompson_column` it lowers the sunshine at the ground by 61 W/m2 on average and
      the 2 m temperature by 0.47 K, all that the ten repairs do together. Upstream took it up against GOES-16 on four
      days: sunshine too strong by 39 W/m2 with it and by 53 without. `WOOF_ICE_SIZE=0` turns this one off;
    - a hex mesh whose finest cell is under 5 km calls radiation every 10 to 15 minutes (12 at 3 km), no longer every 30:
      `--radiation-seconds 1800`. Exact mode keeps 30;
      Measured on three hours of afternoon storms (`convection_permitting`, 3 km, 200 km across; root mean square over
      the cells). The whole step from the last release is 0.48 mm of rain and 0.91 K at 2 m. The radiation interval
      alone moves 0.19 mm and 0.72 K, the new boundary-layer corrections 0.33 mm and 0.53 K, those of the water budget
      0.25 mm and 0.54 K; each of the other groups stays at the level of a start changed by 0.0001 K (0.04 mm, 0.09 K).
      The parts do not add up, storms being storms. `--radiation-seconds 1800 --fast off`, `WOOF_HEX_MPAS_LT1=0` and
      `--physics-correct-skip CU2,LB1,LB2,PB1,PB2,PB3,PB4,PB5,PB6,PB7,RP3,RP9,RP10,RP11,RP12,RP13,RP14,RP15,RP16,RP17,RP18,SD1,SD2,WB6,WB7,WB8,WB9,WB10,WB11,WB12,WB14,WB15`
      together give the last release back to 0.03 mm and 0.06 K, less than that change of the start does;
      A suite on the engine's own schemes moves more (WOOF's Thompson column suite, the same size of case): 0.91 mm and
      3.18 K for the whole step, the mean 2 m temperature 1.00 K lower. With convection and radiation timing put back and
      the repairs that have a switch off, 0.15 mm and 0.67 K are left; without the new correction ids too, 0.05 mm and 0.23 K;
    - a regional `woof hex forecast` on the engine's own suites runs no convection scheme where its finest cell is under
      4 km; the limit was 3 km: `--convection cu_grell_freitas`. Upstream measured six 3 km regions over 6 h against radar:
      fractions skill score at 20 dBZ 0.617 without the scheme and 0.591 with it (HRRR 0.586), better in five of six;
    - every regional `woof hex forecast` treats water at its edge in another way:
      - the limited step now moves vapour, cloud and rain in the outer rings 3 to 5 too, and the pull toward the boundary
        files takes from a cell no more than it holds: `WOOF_HEX_MPAS_LT1=0`. On a 200 km box at 5 km the first step
        differed by up to 0.07 g/kg of vapour. A run continued from an older checkpoint keeps the old way and says so;
      - on the suites of the engine's own schemes, cloud ice, snow and graupel that the boundary files do not hold enter
        as zero, as in MPAS-A, and no longer by WRF's flow-dependent rule. There is no setting for it; a continued run
        names it;
    - the forced edge of a WRF-route domain, `lbc_outflow = "model"`: where the wind leaves the domain the edge passes the
      model's own air, not the boundary file's, and the file's lowest winds are spread over their layer as the model does
      it. `lbc_outflow = "forcing"` is WRF's edge. Nests, strict numerics and exact runs are not affected;
    - nine corrections of cumulus and shallow convection, each with a key in the run file; `false` is WRF's text:
      `cumulus_dry_mass_coupling` and `shallow_dry_mass_coupling` (the water a scheme moves is weighed with dry air, as
      the model's mixing ratios are), `cumulus_rain_ends_with_hold` (Kain-Fritsch rain stops with its event),
      `kf_closed_heat`, `gf_closed_column`, `tiedtke_closed_budget`, `sas_closed_budget` and `nscv_closed_budget` (the
      scheme rains and heats what it takes from its column), `uwshcu_surface_rain` (UW rain is no longer divided by the
      time step twice);
    - corrections of the land, the boundary layer and the radiation in fast numerics, each switched off by its own name
      set to `0` in the environment. `WOOF_FAST_DEFAULTS=0` does **not** turn them off. Strict numerics and exact mode
      have none of them:
      - RUC land: `GPUWM_RUC_GROUND_COVER` (heat between soil and skin passes through the plants),
        `GPUWM_RUC_LEAF_TRANSPIRATION`, `GPUWM_RUC_GROUND_VAPOUR`, `GPUWM_RUC_LEVEL_HEAT`, `GPUWM_RUC_DRAINAGE`,
        `GPUWM_RUC_SNOW_BOOKS`, `GPUWM_RUC_SOIL_BOOKS`;
      - Noah land and sea ice: `WOOF_NOAH_PRECIP_HEAT`, `WOOF_NOAH_ICE_SNOW`;
      - boundary layer: `WOOF_PBL_LAND_HEAT` (the column gets the land's heat at height too, 5 % more at 840 hPa),
        `GPUWM_PBL_SURFACE_FLUX`, `GPUWM_PBL_COLUMN_WATER`, `GPUWM_PBL_AIR_DENSITY`, `GPUWM_BOULAC_COLUMN_HEAT`,
        `GPUWM_KEPS_COLUMN_HEAT`, `WOOF_TKE_VAPOUR_FLUX`, and with the GFS surface layer `WOOF_GFS_SFCLAY_MAVAIL`;
      - radiation: `WOOF_ICE_SIZE` (the size taken for cloud ice and snow), `WOOF_START_SIZES` (the same for the cloud of
        the start, before the first step), `WOOF_MYNN_RESOLVED_CLOUD` (cloud that MYNN does not see is kept);
      - wind farms: `WOOF_WIND_AIR_DENSITY`.
      - `gfs_v17`: `WOOF_GFS_V17_LAND_WATER` (the land's latent heat becomes water with the heat it was made with),
        `WOOF_GFS_V17_SEA_DROPLETS` (TEMPO's rain takes the sea's droplet number over sea), `WOOF_GFS_V17_SAMF_WATER`
        (NOAA's convection schemes no longer make water).
      `docs/regional-fast.md` and `docs/gfs-v17.md` describe each one.
      On the HRRR suite over Kansas (12 km, 18 to 21 UTC in November) the whole step from the last release raises the
      sensible heat flux by 23 W/m2 and the latent by 28 after 20 minutes, by 7 and 9 after one hour, and changes them by
      -2 and +4 after three. With the sun, the start's interpolation and water, the forced edge (`lbc_outflow`) and all
      these switches put back, 2.1 and 2.0 W/m2 are left after 20 minutes, unexplained, and 0.4 or less from one hour on. The largest single part is
      `GPUWM_RUC_GROUND_COVER`: 12 and 4 W/m2 after 20 minutes, 8 and 2 after one hour;
    - in the tropics `woof domain` writes the step used elsewhere, 5 s per km, and the adaptive clock where the grid
      allows it: `--clock fixed`, then halve `time_step` in the file. `--clock tropical-adaptive` starts at the old
      2.5 s per km.
  - **Physics mode decides about repairs.** Upstream switches most of them by the numerics mode alone, so
    `physics.mode = "exact"` under fast numerics ran them. Here exact mode never does, on the WRF route, the hex
    routes and in the preparation (Python and Rust). On the hex routes with WOOF physics, `--physics-mode exact` needs
    `GPUWM_WRF_EXACT=1` beside it to turn the fork's own corrections off too. Correct mode under strict numerics keeps the original words, as
    upstream has it; the fork's own correction keys still apply there.
    That covers `gfs_v17` and the hydrology too: in exact mode the near-surface sea temperature keeps GFS's own latent
    heat and rain, radiation adds no layers above a low model top, and potential evaporation keeps the native module's words.
    Rivers and lakes keep t-route's own step and stage, WRF's oceans their single words, the hourly maxima WRF's hail and
    radar rows, and on the hex route the MYNN surface layer its own search for z/L and the slab ocean MPAS's heat, without snow.
    WRF-Chem's settling, ageing, sulfur and wet removal, the fire's heat and vapour and its hour for the plume call, and the `gfs_v17` land (its
    heat, water and first liquid soil water) keep their original words as well.
    The start and the edges are WRF's own too: clear air where WPS reads no cloud, WPS's lake and open-water temperatures,
    ice and snow, only water vapour taken from the files at the edges, and a time step that divides the boundary interval.
    Sea ice starts at the constant thickness there too. In a default run it starts at the source's own thickness, and where
    the source has none at the prior (1 m north, 0.5 m south); `WOOF_SEA_ICE_THICKNESS=constant` or `hemisphere` still wins.
  - **Repairs both sides had act once.** Where upstream's is compiled the fork's is silent: FQ1 (GF1), FQ2 (the
    land-heat flux), FQ5 and FQ26 (Thompson's closed limiter), FQ17 (the geopotential's boundary order).
  - **Five hex correction ids changed**, because upstream uses them for other findings: the fork's IN7, RP9, RP10,
    RP11 and RP12 are now FQ34, FQ35, FQ36, FQ37 and FQ38.
  - **Packaging.** `recast-woof`'s native programs moved to `recast-woof-rda`, which has no macOS build. `metal-woof`
    is still one wheel: it holds the macOS programs and WOOF-RDA itself. Installed over `recast-woof` or
    `recast-woof-rda` it is refused by name, with the lines that repair the environment. Every pixi environment
    installs WOOF-RDA from the checkout. NVIDIA's NCCL comes only with the GPU extras; the container image leaves it out.
  - **Milbrandt-Yau's closed fallout makes no hail (FQ40).** Upstream 1.2.13's repair measures the lowest layer whole,
    and kept WRF's substep count, which was safe only with WRF's half layer: large hail left a layer faster than the
    layer held it, up to five times the hail in ten minutes of falling. It now takes enough substeps for the speed
    the hail has. Strict numerics and exact mode keep WRF's words.
  - The time-varying solar irradiance (`solar_tsi_opt = 1`, absolute mode) divides by the constant of the sun the run
    uses: 1361 W m-2 with the almanac's sun (now the default), 1370 with WRF's. It would have been 0.7 % too weak.
  - `aer_opt = 1` (Tegen aerosols) runs on nested grids under fast numerics; before, it was refused there. Strict
    numerics still refuse it.
  - Runs with CAM 5.1, fast spectral-bin, Eta Ferrier or MAD-WRF microphysics write a radar field, on the hex routes
    too; an exact run keeps WRF's zeros. The strict TEMPO tables no longer depend on the C library's `atan`.
  - The first history frame now holds surface fluxes and a friction velocity made from the start's ground and lowest
    layer (upstream, since 1.2.12); it held zeros. Over hot ground in weak wind these fluxes have no upper limit and can
    be several thousand W m-2 in that one frame. The forecast does not read them.
  - Found while joining 1.2.13, and repaired here: the MYNN surface layer's fast text did not compile, native hex
    suites stopped at their first output, and on Metal the RUC land surface was refused by the translator.
    With RTE+RRTMGP, whose fast form is now the default, the clear-sky direct sunlight (`SWDDIRC`) was memory nobody
    had written: every fast forecast of the WRF route with it held nonsense there or stopped on a non-finite value.
    A default RTE+RRTMGP run deeper than 191 radiation layers (127 on Metal) would have stopped at its first radiation
    call; it takes the ordinary solvers. The shortwave of the WRF route took 50,000 columns at once and four times the
    memory (6.8 instead of 1.6 GB on a 240 x 240 x 50 grid), which the memory estimate did not count.
    `woof energy plan --topology wrf-tiles` refused every 100 m tile (the terrain drag of the default suite cannot run
    in a tile without a boundary-layer scheme; it is now off there) and every plan in two steps (the middle tiles now
    name the full history they need). In the domain editor, giving a nest an LES closure no longer turns the terrain
    drag of its parent off.
    The fast form of the GBM boundary layer (`bl_pbl_physics = 12`) read the wind shear of a level before another lane
    of its warp had to have written it (upstream's fault too: a missing barrier); the host backend took the old shear.
    With `km_opt = 2` the fast square-root powers, now a default, had not reached the kernel that computes the
    turbulent energy's source.
- `GPUWM_NUMERICS=strict` reaches the `woof hex` commands, which ran fast without a word; `--numerics` still wins.
- `woof go --lakes clm` no longer downloads the `lake_depth` geography by itself; upstream 1.2.12 took that out. It
  stops before the forcing download and names the command to run. To fetch the data first:
  `woof fetch-geog --datasets lake_depth --source ncar`.
- An Icechunk history store begun before a field had an ERA5-style name keeps that field under its old name when a run
  is continued into it. Before, the resume split the field in two half-empty series, and refused a frame offered twice.
- `woof resume` and `woof branch` changed the results of a hex run: they set the regional route's own switch
  (`WOOF_FAST_DEFAULTS`), which turns on faster arithmetic and the engine's repairs that the run had not used. They no
  longer set it. Both take `--restart-other-build`, for a run of an earlier release.
- In a hex run without the fast path, `WOOF_FAST_DEFAULTS=0` is now the same as leaving it unset; before, it switched
  the engine's repairs for Thompson, MYNN and RUC on.
- The histories of the WOOF-ArWen column default hold the direct sunlight, the diffuse sunlight and the cosine of the
  sun's angle (`swddni`, `swddif`, `coszr`) in every run; a run that wrote no checkpoint left them out, a continued run
  among them. The model's own words were never affected.
- `--history-vars` takes `ust`, `znt`, `snowc`, `lai`, `canwat`, `grdflx`, `sfcrunoff` and `udrunoff`, which the
  histories already held.
- `--physics cu_physics=3 --physics ishallow=1` on a hex run is no longer refused as a Grell key without a Grell scheme.
- Metal: the hex suites whose 32-bit sine and cosine came with 1.2.12, and the hail diagnostics, translate again (`sinpif`,
  `cospif` and `lgammaf` were unknown to the translator).
- Hex column route: a run with RCON (`mp_physics = 29`) or CAM radiation (`ra_lw_physics` or `ra_sw_physics = 3`) can be
  resumed from a checkpoint. It stopped with "restart payload arrays do not cover this seam".
- **Changes results** of a resumed hex column run with RCON or Thompson with predicted hail (`mp_physics = 29` or `38`): the
  resumed run keeps the checkpoint's surface aerosol emission, so it continues as the unbroken run does. Before, it set
  the emission again from the lowest level of the running forecast. Checkpoints written before this resume as well.
- A hex checkpoint with an aerosol-aware microphysics scheme can be cut for another number of cards when the cards
  differ in whether the scheme filled in its own aerosol. That was refused.
- A resumed one-domain forecast with Thompson aerosol-aware microphysics keeps its settled-cloud total (CLOUDNC); 1.2.13
  dropped it at every resume. No other field was affected.
- A forecast continued from a checkpoint of before 1.2.13 names each scheme that was repaired without a setting.
- `woof resume` and `woof branch` of a default hex run work again, and so does giving the same command again: each keeps
  its record of the run in a file of its own (`door-request.json`, `forecast-request.json`).
- Grell-Freitas forecasts (`cu_physics = 3`) on CUDA keep their compiled kernel between starts. It was compiled again
  at every start, 4 to 8 minutes each time.
- A hex run compiles its physics kernels ahead of time again; that step had stopped with a `parent_id` warning
  and each kernel was compiled when it was first called.
- WOOF-RDA's regional 4D-Var runs again: it stopped at its first adjoint step (`Unhandled kernels in compiled
  adjoint`) since the transport step computes the moisture-advection rate for the cumulus schemes (#1667). The
  4D-Var's physics runs no cumulus scheme, so the two kernels need no derivative there.
- New correction `gf_thin_layer_downdraft` (correct-mode FQ33, default on; off in exact mode). WRF's Grell-Freitas
  cumulus (`cu_physics = 3`) returns NaN when the layers near its downdraft's start are thinner than about a tenth, in
  pressure, of the depth below. A scaling constant that cannot overflow is now used in those columns.
  Columns that WRF finishes keep every word: checked on nine grids of 72 real columns, 49 to 1,024 levels.
- RRTMG-K radiation (`ra_lw_physics = ra_sw_physics = 14`) runs again in a default (fast) WRF-route forecast. Every
  release from `metal-v1.2.4.1` until this one stops at the first shortwave call (`'CudaSWK' object has no attribute
  '_fast_lock'`), on CUDA and Metal. A hex run was affected
  only when continued with `woof resume` or `woof branch`; strict numerics were not affected.
- Metal: upstream 1.2.13 turns `WOOF_REGIONAL_FAST_LIBM` on by default (32-bit math functions in the regional physics).
  On Metal it stays off, as in earlier releases: with it on, Noah land (`sf_surface_physics = 2`) lost the liquid soil water
  below the top layer and the heating of Grell-Devenyi cumulus (`cu_physics = 93`) moved by up to 2 % of its largest value,
  both without an error. The cause is not known. `--arwen-plus` leaves it off there too.
  `WOOF_REGIONAL_FAST_LIBM=1` turns it on as an experiment, with a line in
  the log; Noah and Grell-Devenyi then still keep their ordinary functions. Metal runs of earlier versions that set it by
  hand (also through `GPUWM_FWD_SPEED=1` or `WOOF_FWD_SPEED_ALL=1`) with one of the two are affected; no default, suite or
  `--arwen-plus` run was. CUDA takes upstream's default.
- Metal, `metal-v1.2.4.32` to the last release before this one, `gfs_v17` suite only: the radiation lost the clouds in the
  sunlight from the second radiation call of a run on. On the test's real columns up to 660 W/m2 too much reached the ground
  under cloud, without an error; longwave, clear sky and the first call were right. The kernels write through addresses kept
  in a struct, and what read their results next did not wait for them. Any kernel that is handed such addresses is ordered
  now. CUDA was not affected.
- Metal, `metal-v1.2.2.49` to the last release before this one, `gfs_v17` suite only: the land (Noah-MP) in its 32-bit form,
  which a default run uses, was wrong under plants: the skin temperature was several K off in most vegetated columns of the
  test, 468 K in one, and not a number in another. Metal's compiler builds this large kernel wrong in its ordinary form
  since our work-around for another of its faults (binary64 constants) came in; the form that keeps the smallest numbers is
  right (within 0.0001 K of NOAA's Fortran, as on CUDA) and is used now, also for the land of
  `WOOF_GFS_V17_FAST_FORWARD=1`. Strict runs and CUDA were right.
  How far either fault moved a whole forecast was not measured: repeat Metal runs of `gfs_v17` made with those versions.
- Metal, every release before this one: RTE+RRTMGP radiation drew other random numbers than CUDA for where in a column its
  clouds overlap. Metal reads a 64-bit literal inside a template as 128 bits, so the step that jumps ahead in the random
  sequence was wrong. In the test 185 of 224 sampling points drew other numbers. The mean cloud
  cover stayed the same within the scatter of the draws (0.262 against 0.261 on 64 random columns); single columns and hours
  differed from CUDA's as with another random seed. Cloudy Metal runs with this radiation change in detail for this reason.
- Metal: `WOOF_REGIONAL_LES_FAST_LIBM` (the large-eddy closures, `km_opt = 2`, `3` and `5`) also stays off by default there:
  with it the mixing coefficients are ten times further from the strict form (1e-4 against 1e-5). `=1` turns it on.
- Fix: the GSD 4.1 MYNN boundary layer (`bl_mynn_version = "gsd_41"`) with WOOF-ArWen+ and `WOOF_REGIONAL_FAST_LIBM=0`
  stopped with an error about its workspace. This is a fault of plain upstream 1.2.13 too; on Metal, where that switch is
  off, it would have stopped default runs.
- Fix (Metal): a start from a source without a skin temperature stopped in 1.2.13's new check of that field.
- Fix: the global ocean grid builder and the ensemble training archive read NetCDF files under the lock every other reader
  takes. The NetCDF library is not safe in threads, so a second reader could stop the process.
- Fix: YSU (`bl_pbl_physics = 1`) in calm air. This is a fault of plain upstream 1.2.13 too: in its default (fast) runs a friction velocity of 1e-13 m/s
  gave a heating that was not finite. YSU now keeps its 64-bit repair of that case in every run.
- Metal: regional gradients and 4D-Var with the Noah land surface load again. Every release from
  `metal-v1.2.10.327` (#1840) until this one stops with a `WorkaroundDrift` error when it loads the Noah gradient
  kernels on a Mac. No result was wrong, and CUDA was not affected.
- Metal: NextGen's CFE runoff, the vortex initialiser, the hex tropical-cyclone potential intensity and SNICAR albedo
  with impurities (`opt_alb = 3`) run again; they stopped with a compiler error. The vortex initialiser also compiles
  on the CPU backend. NextGen's continuous routing initialisation is refused by name off CUDA. CUDA is unchanged.
- Metal: the default Grell-Freitas cumulus (`cu_physics = 3`; not `cu_gf_version = 'wrf_461'`) and the hex RRFS
  suites' copy of it now build in 3 to 4 minutes the first time they run. The first took 17 to 60 minutes before.
  No result changes.
- **Changes results** on graded hex meshes, column route (the plain `arwen_mpas_column` suite too), correct mode: the
  subgrid gust of `sf_sfclay_physics` 1, 5, 7 and 91 and the MYNN boundary layer (`bl_pbl_physics = 5`) read each cell's own spacing by default, as in MPAS,
  not the mesh's finest one. In two 6-12 h Rockies cases the means hardly moved. `physics_cell_dx = false` goes
  back (drag included, so not exactly for the plain suite); exact mode, uniform meshes and `pbl3d_opt = 1` keep one spacing. Older checkpoints keep theirs.
- **Changes results** of hex column-route runs with the slab or Pleim-Xiu land surface, in correct and exact mode:
  each cell takes its land type's moisture availability from LANDUSE.TBL, as WRF does, not 1 (a wet surface). In a
  summer case the first hour's evaporation fell from 1.47 to 0.57 mm (slab) and from 2.36 to 0.68 mm (Pleim-Xiu).
  New hex setting `landuse_mavail`: `false` goes back, in correct mode. Older checkpoints
  keep their 1.
- The hex RRFS fork route applies, in correct mode (the default), the MPAS suite route's findings where the fork
  runs the same scheme text: FQ2 (YSU), FQ3 and FQ10 (MYNN surface layer), FQ4, FQ8 and FQ9 (Noah), FQ5 and FQ26
  (Thompson) on the 1d6e370e row, and FQ3, FQ10 and FQ6 (RRTMG longwave) on both rows. Default RRFS results change
  (FQ6 runs in every RRFS suite, hrrrv5 included); exact mode is unchanged. Skip one with `--physics-correct-skip`.
- WRF-Chem `dust_opt = 4` (opt-in): the University of Cologne dust scheme (Shao 2001, 2004 and 2011 through
  `dust_schme`, default 2), from WRF v4.8.1's public-domain `module_uoc_dust.F`, `module_qf03.F` and
  `module_soilpsd.F`, word for word against a WRF v4.8.1 oracle (24 cases: every soil texture, three schemes, four
  land-scheme air-dry tables, two steps). WRF route and hex `wrf_chem`, CUDA, Metal and CPU. Reads the run's
  SOILCTOP (written at preparation for every dust run), EROD and the land scheme's DRYSMC; writes EDUST1-5,
  UST_T, ROUGH_COR and SMOIS_COR. No default changes.
- New correction `thompson_warm_rime_to_rain` (correct-mode FQ26, default on; off in exact mode). At or above 0 C
  Thompson's snow and graupel collect cloud water that stays liquid, but WRF books it as snow and graupel with no
  freezing heat and then melts it, cooling the melting layer by Lf times the collected mass. WRF's own branch for
  `dt > 120 s` sends that water to rain; correct mode now does so at every `dt` (`mp_physics = 8`, `28`, `38`; the
  hail-aware scheme's rime volume goes with the mass). Default results change for Thompson runs with `dt <= 120 s`
  where snow or graupel meet cloud water above 0 C. Exact mode stays WRF's, word for word.
- New correction `eclipse_dims_every_shortwave` (correct-mode FQ32, default on; off in exact mode). WRF 4.8.1's
  radiation driver hands the eclipse obscuration to Dudhia, GSFC, New Goddard and RRTMG shortwave only, so CAM,
  Fu-Liou-Gu, RRTMG-K and GFDL Eta radiate the full sun under the shadow. woof has always dimmed them after the
  call; that is now registered as FQ32, so default results do not change. Exact mode, and
  `--physics-correct-skip FQ32`, leave those four schemes undimmed, as WRF does. Also, an FLG run inside an
  eclipse window no longer stops on a shape mismatch when it dims (FLG holds its columns flat); exact-mode CAM,
  FLG, RRTMG-K and GFDL Eta checkpoints now echo the key as false.
- WRF-Chem GOCART sulfur: opt-in source `wrf-gocart-bg` reads WRF-Chem's own background oxidant file for
  `backg_oh`, `backg_h2o2` and `backg_no3` on the regional route, in place of `cams-oxidants`. The file is either
  prep_chem_sources' `-gocartBG.bin`, carried onto the run's levels as `chem/convert_emiss.F` does (word for word
  with WRF v4.8.1), or convert_emiss's `wrfchemi_gocart_bg_d01`. The user supplies the file; WOOF does not ship or
  fetch it. It is filled once at the start and held, as real.exe holds it. Hex refuses the source by name.
  `cams-oxidants` stays the default, so no default result changes.
- Hex AFWA diagnostics (MPAS v8.4.2 suite route): correction FQ18 (correct mode, the default). Precipitation
  type now takes the cloud top at the first level from the top above 80 % RH that is not already in the saturated
  layer, as the WRF route's `afwa_ptype_cloud_top_intent` does; WRF's `.and.`/`.eqv.` precedence re-takes it at
  every level that is not a saturated continuation. Exact mode and `--physics-correct-skip FQ18` keep WRF's words.
  Only runs with `config_afwa_ptype_opt` change; the receipt's `afwa_diagnostics` names `correct_mode: ["FQ18"]`.
- AFWA precipitation type, correct mode (FQ18, both routes): a cold precipitating column with no level above 80 % RH
  has no cloud top under the corrected reading; it now keeps WRF's literal cloud top. Before, its rain, snow, ice,
  freezing-rain and snowfall accumulators turned NaN for the rest of the run. Exact mode is unchanged.
- Hex RRFS fork dycore: correction FQ30 (correct mode, the default). Under `config_horiz_mixing = '2d_fixed'`,
  u and w are now mixed at `config_h_mom_eddy_visc2`, which MPAS reads and never uses: it mixes momentum at
  `config_h_theta_eddy_visc2`. Exact mode and `--physics-correct-skip FQ30` keep MPAS's words. Default runs
  (`2d_smagorinsky`, both values 0) do not change.
- `woof.hex.flood.crest` kinematic routing, correct mode (the default): new correction CREST-C4 solves each
  cell's kinematic-wave equation to convergence. EF5 stops at an absolute residual of 0.01 (m or m2) after at
  most 10 iterations, so runoff under about 1 cm per step was either routed as no flow and lost (5 or 50 mm/h on
  5-minute steps) or passed straight through with no storage (0.5 mm/h). Correct-mode kinematic discharge changes; exact mode is EF5's words as before. Opt-in scheme, so no
  default forecast changes.
- SFIRE: a fire-nest sizing check before the first fire step. It bounds how far the fire can spread by the end of
  the forecast (WRF's `fire_ros` head-fire rate on the fuel map at the wind bound and the steepest slope, times the
  time from ignition) and, when that reaches the `fire_boundary_guard` band, names the nest size the fire needs.
  New keys `fire_nest_check` (`"warn"` by default, `"refuse"`, `"off"`) and `fire_nest_check_wind` (m/s; 0 reads
  the starting wind). Before, such a run died mid-run with `FireBoundaryReached`. It reads only: no run's words
  change.
- New opt-in `woof.hex.flood.hand`: HAND on the D8 network and HAND inundation depth on the device (CUDA and
  Metal), by EF5's power law (EF5 d71621b9) or FIM's rating curves (NOAA-OWP/inundation-mapping afce9e4e).
  Word-exact against both in exact mode. Corrections HAND-C1 to HAND-C3 are on in correct mode, the default. No
  default change.
- New opt-in `woof.hex.flood.crest`: EF5's CREST water balance with kinematic-wave and linear-reservoir routing
  on the device (CUDA and Metal), on the shared D8 network `woof.hex.flood.d8`. Word-exact against EF5 d71621b9 in
  exact mode. Corrections CREST-C1 to CREST-C3 are on in correct mode, the default. No default change.
- Hex fire patch: the opt-in, non-WRF crown fire (`fire_crown`, `fire_crown_cbh`) now runs on the patch's fire
  grid (`[fire]` of `woof hex forecast --fire-patch FIRE.toml`). Its canopy fluxes reach the cells above it
  through WRF's crown release; it is carried in checkpoints, labelled non-WRF in `fire-patch-receipt.json` and
  `fire-patch.nc`, and refused in exact mode. It used to be accepted and ignored. No default change.

- Hex MPAS suite route: WRF-Solar MAD-WRF's cloud tracers (`config_madwrf_opt = 2`) now run on a limited-area
  mesh. The tracer rows take WRF's rule for a tracer without boundary data, `flow_dep_bdy` in the specified rings
  after each RK scalar update (outflow copies the first cell inside, inflow is 0), and the nudge skips the
  specified rings as WRF's skips its specified zone. Global runs are unchanged word for word; before, a
  limited-area run was refused.
- WRF-Chem `chem_conv_tr = 1` (WRF's default) under Grell-Devenyi (93) or Grell 3D (5, `cu_diag = 1`) now runs
  WRF-Chem's subgrid convective transport of the chem species (`grelldrvct`, `module_ctrans_grell.F`, with
  `conv_tr_wetscav` 0 or 1, closed on convtrans_prep's averaged rain `raincv_b`) on `radm2`, `radm2sorg`,
  `gocart_simple` and `dust`, on the WRF route and the hex `wrf_chem` block, on CUDA and Metal. Word for word against
  WRF v4.8.1 compiled unmodified. It was refused before. Refused by name: every other cumulus scheme (WRF 4.8.1 stops
  that run: `chem_conv_tr=1 requires cu_diag=1`; GF and KF-CuP move chem in their own unported code),
  `conv_tr_aqchem = 1` on `radm2sorg` (AQCHEM in the updrafts), `ishallow = 1`, and sets with no WRF package. New `[shared]` keys `conv_tr_wetscav`
  and `conv_tr_aqchem` (WRF defaults 1).
- WRF-Chem `chem_conv_tr = 1` (WRF's default) with `cu_physics = 0` on `radm2`, `radm2sorg`, `gocart_simple` and `dust` is
  now refused by name, on the WRF route and the hex `wrf_chem` block. WRF 4.8.1 stops that run (`chem_conv_tr=1 requires
  cu_diag=1`, chemics_init.F:406); woof accepted it and the transport silently did nothing. Set `chem_conv_tr = 0`.
- Noah-MP dynamic VIC runoff (`sf_surface_physics = 4`, `opt_run = 8`), **exact mode now gives gfortran's words where
  the port's runoff was NaN.** WRF's routine, built with gfortran, ends with `MIN(RUNSRF, QINSUR)`, an x86 `minss` that
  returns QINSUR for a NaN runoff (all inflow runs off), and its `**` is glibc's `powf`, which raises a negative base to
  an integral power (`BB + 1 = 2` at `BBVIC = 1.0`) rather than giving a NaN. The port now does both (each MIN and MAX
  in the routine takes the operand order of the gfortran build's assembly). On 600,000 constructed columns exact mode
  differs from gfortran in 0 of 1.8 million words; it differed in the 102,867 columns whose runoff it gave as NaN, and
  only those change. No other option's words change.
- New correction `noahmp_dvic_i0_moisture_floor` (correct-mode FQ31, default on; off in exact mode). A soil substep can
  leave Noah-MP's top-layer moisture negative in a very dry column under light rain, and dynamic VIC's infiltration
  capacity `I_0` then raises a negative base to a fractional power (a NaN). The moisture `I_0` is computed from is
  floored at 0, the floor the routine itself sets after infiltrating. **This changes `opt_run = 8` results** in such
  columns (exact mode runs off all their inflow, as gfortran; with FQ31 78 % of it on average). The Noah-MP v5.0
  opt-in package gets the same correction as RP12. `--physics-correct-skip FQ31` (WRF route) or `RP12` (v5.0) turns it
  off.
- New corrections `noahmp_dvic_defined_start` and `noahmp_dvic_capacity_base_floor` (correct-mode FQ28 and FQ29,
  default on; off in exact mode). Noah-MP's dynamic VIC runoff (`sf_surface_physics = 4`, `opt_run = 8`) handed an
  unassigned depth to its first saturation-excess call wherever the inflow exceeds the point infiltration capacity
  (the port kept a NaN there, which always took the routine's third iteration), and that iteration raised a negative
  infiltration-curve base to a power, which gave the column a NaN surface runoff. FQ28 starts the depth at
  `MIN(I_MAX - I_0, DP)`, the value the routine's sibling branch sets; FQ29 floors the base at 0, the routine's own
  other branch. These are the corrections the Noah-MP v5.0 opt-in package makes (its OB6 and RP11). **This changes
  `opt_run = 8` results** (no other option compiles or runs different words): on 600,000 constructed heavy-inflow
  columns the routine gave a NaN runoff in 26% of them, and none with both corrections. Exact mode keeps the port's
  words; `--physics-correct-skip FQ28,FQ29` turns them off.
- New correction `bioemi_ket_added_once` (correct-mode FQ23, default on; off in exact mode). WRF-Chem's
  `add_biogenics` (`bio_emiss_opt = 1`) adds RADM2's biogenic ketone (`ket`) flux twice: in its common block and
  again in its CRIMECH-only block, whose guard RADM2 also passes. It is now added once. `bio_emiss_opt = 1` results
  change in `ket` only, by exactly one add of its biogenic flux per step. Exact mode keeps WRF's double add, word
  for word against WRF v4.8.1.
- WRF-Chem Wesely gas dry deposition now takes its season from the day WRF hands it: the clock's current day
  of year counted from 0 (`ijulian`), advancing through the run and the same after a restart. woof read the
  run's start day counted from 1 and held it all run. **This changes chem results** wherever the two disagree on
  the season (winter is day < 90 or > 270): runs that cross 1 April or 29 September (31 March and 28 September
  in leap years) at 00Z, and runs that start on the day before either (31 March or 28 September, a day earlier in
  leap years). Word for word against WRF v4.8.1's
  clock (`external/esmf_time_f90`) and `module_dep_simple.F`, step by step over six cases.

- WRF-Hydro opt-in: streamflow nudging with temporal and bias persistence (`temporalPersistence`, WRF-Hydro's
  default, and `persistBias` with `maxAgePairsBiasPersist`, `minNumPairsBiasPersist`, `invDistTimeWeightBias`,
  `biasWindowBeforeT0`, `noConstInterfBias`), as WRF-Hydro's nudging build runs them: each gauge keeps its last
  `nLastObs` observations with the modelled flow, and a gauge's reach with no observation in reach takes the decaying
  persisted nudge. The `nudgingLastObs` file is read at the start and written beside each HYDRO_RST file; woof
  checkpoints carry the window. Graded bitwise against WRF 4.8.1's `hydro/` built with nudging (four coupled
  variants and a restart case). Before this `temporalPersistence = .true.` was refused.
- WRF-Hydro opt-in (WRF 4.8.1 tree): a named `diversions_file` is read as HYDRO_ini reads it, and `UDMP_OPT = 1`
  Muskingum-Cunge reaches divert their upstream inflow as drive_CHANNEL_RSL does. As in WRF, the second and later
  diversions' gauge names are read from the first's (netCDF-Fortran applies `start=(/i/)` to the string), and a name
  read past the string length turns all diversions off; woof warns. Graded bitwise against WRF 4.8.1's `hydro/`.
  Before this a named `diversions_file` was refused.
- SFIRE crown fire, opt-in and non-WRF: `fire_crown = 1` ignites a fire-grid node's canopy when the surface
  fire-line intensity exceeds Van Wagner's (1977) critical intensity (canopy base height from
  `CANOPY_BASE_HEIGHT` or `fire_crown_cbh`, foliar moisture `fuelmc_c`). `fire_crown = 2` ignites it when the
  surface heat flux exceeds `hfgl`. The canopy then burns WRF's canopy fuel (`fci_d` at `fcbr = fci_d / fct`)
  and fills CANHFX/CANQFX, which WRF leaves zero, with heat `cmbcnst` per kg and water `fuelmc_c + 0.56` per
  kg. New history fields `FIRE_CROWN_TIGN` and `FIRE_CROWN_FUEL`. Exact mode refuses it. No default change.
- WRF-Chem namelists and chem configs: `biomass_burn_opt != 0` on `gocart_simple`, `radm2` or `radm2sorg`, and
  `seas_opt = 2` on `radm2sorg`, are now refused by name. They used to import and run with no fire and no sea salt,
  where WRF would emit both (`add_emis_burn`, and SORGAM's `sorgam_seasalt_emiss`). Fire smoke runs on the `smoke`
  set. On sets where WRF does nothing different either (e.g. `dust`), both values still import.
- RADM2/RADM2SORG: `bio_emiss_opt = 1` (WRF-Chem's simple Guenther biogenic emissions) and `bioemdt`, on the WRF
  route and the hex `wrf_chem` block, from `[shared]` or a WRF namelist. Opt-in: the default 0 adds nothing.
  Word for word against WRF v4.8.1's `module_bioemi_simple.F` and `add_biogenics`. The scheme needs USGS land use.
  BEIS and MEGAN (2-4) stay refused by name.
- WRF route output metadata: `ECOBSC` and `ECMASK` now carry WRF 4.8.x's Registry text, `ECLIPSE OBSCURITY` and
  `ECLIPSE MASK`, both with units `dimensionless` (they said `SOLAR ECLIPSE OBSCURATION FRACTION` and an expanded
  mask description, with units `1`). Attributes only; no values change.
- Hex MPAS suite route, `--physics slope_rad=1`: checkpoints and `--restart-from` (and a correct-mode native
  restart's continuation) now carry the held radiation call, so a split run equals the straight run bit for bit;
  a resume that changes the slope options is refused by name. MPAS's ocean mixed layer now reads the slope flux,
  as WRF's does. Off by default; no default result changes.
- **Changes results** of hex column-route runs with EEPS (`bl_pbl_physics = 16`) or with MYNN's
  `bl_mynn_tkeadvect = true`: the TKE they transport goes back to the dynamics. Before, it restarted from zero every
  step, and an EEPS summer case stopped with non-finite fields. Exact mode too. No default change.
- Hex MPAS suite route, `--physics-mode exact` with `wrf_chem` chemistry: the chemistry now takes exact mode's settings.
  It always ran with correct mode's; with `chem_in_opt = 1` that includes how the start composition's lowest levels
  are read. MICM chemistry had the same gap: its TUV-x photolysis ran on the GPU in exact mode, and now takes the
  host route as documented. An exact-mode chemistry run changes; default runs do not.
- Hex MPAS suite route: `aerosol_mp_coupling = "diagnose"` runs beside `mp_thompson_aerosols`; the
  chemistry's aerosol mass sets the suite's `nwfa` and `nifa`. It was refused before. Opt-in. No default change.
- `woof hex forecast` on the column route runs WRF-Solar's MAD-WRF hydrometeor tracers (`--physics madwrf_opt=2`,
  opt-in) as WRF does. Before, the option was accepted and only half applied: `tr_qc`, `tr_qi` and `tr_qs` were
  transported but started at zero, and qc, qi and qs were never nudged toward them. The tracers now start equal
  to the starting qc, qi and qs (real.exe's `Init_madwrf_tracers`), and each step before the microphysics the
  WRF route's own `Cloud_tracer_nudge` relaxes the waters toward them while the run is younger than
  `madwrf_dt_nudge` minutes. `madwrf_opt=1` is WRF's `mp_physics=96` with `use_mp_re=0` and already ran.
  Refused by name: `madwrf_cldinit=1`, and `madwrf_opt=2` on a limited-area mesh or off CUDA.
- MAD-WRF (`mp_physics = 96`) now runs under Kain-Fritsch and Grell-Freitas convection, on the WRF route and on
  the hex column route; the engine refused both pairings ("KF has no verified phase-output contract"). WRF
  pairs them: MAD-WRF's package carries qi and qs and no qr, so KF returns separate ice and snow and folds its
  rain into qc. No other scheme's results change.
- WRF namelist import: `chem_opt = 300` with `emiss_opt = 6` (WRF-Chem's stock GOCART emissions) now imports.
  It runs WOOF's GOCART inventory rows, which are WRF's `emiss_opt = 6` block, on their first source
  (`edgar-v81`), and the hex `wrf_chem` block accepts the same switch. It was refused before. `emiss_opt = 0`
  still emits nothing.
- WRF-Hydro opt-in: `UDMP_OPT = 1` runs (the National Water Model's user-defined mapping on Route_Link reaches,
  `channel_option` 1 or 2): udmap_file's spatial weights, RunOffDisag, drive_CHANNEL_RSL and the NHDPlus bucket
  (`GWBASESWCRT` 1 or 4, `bucket_loss`). Graded bitwise against WRF 4.8.1's and 4.7.1's coupled `hydro/`. Before
  this `UDMP_OPT = 1`, `GWBASESWCRT = 4` and `bucket_loss = 1` were refused. `UDMP_OPT = 0` runs are unchanged.
- A tiled run that replays a captured radiation step (`use_graph`, off by default and set by no command) with RTE+RRTMGP
  runs again. Since 7 December it stopped with `RestartManifestError` on RRTMGP's captured-graph buffers.
- WRF-Hydro opt-in: streamflow nudging (`&NUDGING_nlist`) runs with `UDMP_OPT = 1`, as WRF-Hydro's nudging build
  does: gauge observations from 15-minute USGS timeslice files nudge the Route_Link reaches, spread along the channel
  when a gauge's radius reaches past half its reach. Graded bitwise against WRF 4.8.1's `hydro/` built with nudging.
  `temporalPersistence = .true.` (WRF-Hydro's default) is refused by name; with `UDMP_OPT = 0` the group is refused,
  since WRF-Hydro never applies a nudge there. Checkpoints carry the nudges and the observation window.
- `mp_physics = 38` without its hail table: the refusal now also names the command that builds it,
  `woof fetch-tables --schemes thompson38`, what that needs (Linux x86_64, gfortran and dpkg-deb), and
  `--from FOLDER` for other hosts.
- WRF-Hydro opt-in: the routing now follows WRF 4.8.1's `hydro/` by default (`--wrf-hydro-version wrf_481`).
  On Route_Link reaches (`channel_option` 1 or 2) with lakes, a reservoir reach passes its outflow downstream;
  under WRF 4.7.1's tree it was overwritten with zero, so no lake water left the lake. An empty `diversions_file`
  is read by default. `--wrf-hydro-version wrf_471` (`[wrf_hydro] version = "wrf_471"`) keeps the 4.7.1 words.
  Runs without `--wrf-hydro` are unchanged.
- Hex: WRF's add-on options `slope_rad`, `topo_shading`, `shadlen`, `ra_sw_eclipse`, `ghg_input`, `swint_opt`,
  `couple_farms`, `aer_opt` (with its `aer_*` knobs) and `solar_tsi_opt` (with `solar_tsi_source`, `solar_tsi_mode`)
  no longer count as naming the run's physics. `--physics slope_rad=1` alone (or any of them alone)
  now runs the default MPAS suite with the option on; before, it took the WOOF column route. A run that names its
  physics any other way (a suite, a scheme key, a namelist, `--convection`, a backend) is unchanged.
- Hex MPAS suite route: `--physics aer_opt=1` (Tegen climatology) and `aer_opt=2` (user aerosol,
  fixed or from `auxinput15`) in the RRTMG shortwave, on the WRF route's optics kernels.
  Opt-in. No default change.
- Hex `aer_opt=2`: a global latitude-longitude `auxinput15` file is accepted on a global mesh. Its
  extrapolated edges left a sliver at the date line and the poles, so every such file was refused.
  A mesh whose sphere radius is not 6371229 m is accepted too; it was refused as not covered.
- Hex MPAS suite route: a run with `solar_tsi_source` naming several files no longer fails when it writes its
  first diagnostics. The history identity now binds each file by content.
- `woof hex forecast --physics-suite rrfs_v2_dev` and `rrfs_v2_tempo_candidate`, and the other
  column suites that share their GSL drag file, start again on the column route.
  Since 2026-11-13 they stopped with `KeyError: 'file'` while reading the mesh's `ugwp_oro_data` file.

- Hex MPAS suite route: WRF-Solar MAD-WRF's cloud tracers (`config_madwrf_opt = 2`) also run on the Metal GPU.
  They were refused on Metal by name.

- Tests, tools and direct library calls no longer compile 29 of WOOF's 136 directly compiled CUDA kernels again in
  every process, among them Fast-SBM (8 to 11 minutes on a loaded A6000), WSM5, MSKF and WDM7. The cache refused any
  source that includes a header; it now keeps them, keyed by the bytes of every header. Forecast commands had a second
  store and gain nothing. This cache folder is now limited to 4 GiB, longest unused images deleted first
  (`WOOF_NVRTC_CACHE_MAX_GB`, 0 for no limit). No image changes.
- WRF-Hydro opt-in: a forecast coupled to WRF-Hydro (`--wrf-hydro`) writes checkpoints and resumes from them.
  The checkpoint carries the whole routing state (soil and heads on the routing grid, channels, lakes and
  reservoirs, bucket and aquifer, accumulators, clocks). A resumed run takes the same words as one never
  stopped. A resume whose WRF-Hydro tree, routing options, grids, steps or domain differ is refused by name.
  WRF-Hydro's own `HYDRO_RST` files are written every `rst_dt` minutes and read from `RESTART_FILE`
  (`rst_typ`, `GW_RESTART`, `RSTRT_SWC`), bitwise against WRF 4.7.1's and 4.8.1's `hydro/`. Before this,
  checkpoints of coupled runs and `RESTART_FILE` were refused. A coupled run with `rst_dt > 0` (or `rst_dt <= 0`
  across the first of a month) now writes those `HYDRO_RST` files into its output directory, as WRF-Hydro does;
  `rst_bi_in`/`rst_bi_out = 1` are refused by name. Runs without `--wrf-hydro` are unchanged.

- `solar_tsi_opt = 1`, both routes: a TSI series with a gap inside the run is refused at the start (the run
  stopped when it reached the gap), and a run may end on the last noon before a gap.
- Hex MPAS suite route: `--physics solar_tsi_opt=1` (time-varying solar irradiance, the WRF
  route's series and scaling) and `alb_sol=1` (HRRR's sun-angle land albedo, also Noah's
  background). Opt-in; needs the RRTMG shortwave. No default change.
- Fix: hex partial-depth bands ran with no vertical wind from the parent at the band's top. The band acts on the
  regional step's kernels by name, and the faster column solves that came with upstream 1.1.6 were not on its list.
  Every release from `metal-v1.1.6.1` (2026-11-08) has the fault. It was reachable from the Python API only: no
  forecast command starts such a band. In the envelope the child's theta' error was 0.093 K, where it should be
  0.004 K (gravity wave) and 0.050 K (bubble); both are back to those values. Since the 1.2.0 sync the
  scalars' flux through the interface was missing too. With several scalars cut into tracer groups
  the flux was always missing; each group now gets it. A run now stops if its column solve or scalar flux uses a
  kernel the band does not act on.
- MPAS-Ocean E3SM lane with the GOTM add-on, correct mode: Bougeault and Andre's length (`len_scale_method = 6`) takes
  the distances at which a parcel's energy is used up, up and down, or to the last layer (`woof_e3sm_gotm_length_search = 'energy'`). GOTM's
  rise is one layer short and its search downwards has the wrong sign. With GOTM's length limit off, lengths in stable
  water become much shorter. Exact mode keeps E3SM's words.
- `woof hex forecast` on the column route admits Eta (`mp_physics = 95`) and MAD-WRF (`mp_physics = 96`),
  which were refused because their species rows do not begin qv, qc, qr. Each reads the init species it has a
  slot for and starts the rest at zero; neither forms a reflectivity (WRF writes none), so a radar step no longer
  stops the run. No other row changes.
- Hex MPAS suite route: WRF's `slope_rad`, `topo_shading` and `shadlen`, opt-in as `--physics slope_rad=1`
  (`topo_shading=1`, `shadlen=METRES`). The land surface, sea ice and CLM lake read the shortwave on each
  cell's slope, and with `topo_shading=1` only the diffuse part where terrain hides the sun. It uses the
  WOOF column route's mesh slope fit and shadow march. MPAS v8.4.2 has no such option, so the receipt marks
  them as WRF options. Off by default; no default result changes.
- A netCDF file opened just after it was written no longer fails at random with "[Errno -101] NetCDF: HDF error"
  (Linux and macOS). HDF5 locks a file while it writes it, and a process started by another thread in that moment
  kept the lock for a few milliseconds after the file was closed. The readers of just-written frames now wait up to 5 s
  for such a lock, and the most frequent process starts of a live run (the Metal translator, product renders, memory
  probes, the hex pool readers) wait up to 0.5 s for this process's netCDF writes to end. A
  damaged file is still refused at once. With `WOOF_WRFOUT_WRITER=python` this error stopped the run and set the
  good frame aside; the default writer was not affected. The hex route and the UKV reader now share the WRF route's
  netCDF lock instead of having their own, and one unlocked open in a moving run takes it. No output changes.
- Tests: a nested step and a global hex step fail when they make a host transfer that is not on a list with its reason,
  and on Metal when an operation falls back to NumPy. The guard found one: `cupy.putmask` with one value, which clips
  negative scalars in each hex step, now runs on the GPU. Same words.
- Fix: a `--nn` tap store that cannot be written (a full disk) now says which store, why, and that the recording
  is incomplete. It raised the storage library's own error. No result changes.


- Hex MPAS suite route: WRF's `--physics swint_opt=1` (surface shortwave and `gsw` interpolated
  with the sun on every step, on the WRF route's kernels), `swint_opt=2` (FARMS) and
  `couple_farms=.true.` (FARMS's shortwave for Noah and the sea ice). Opt-in; needs the RRTMG
  shortwave. No default change.
- Fix (Metal): device arrays have `.flat`, as CuPy's do. Seven tests of the physics driver use it.
- **Default change:** `carry_fallout` in a `partial_nest` table now also supports Lin (2) and Goddard (7 and 97), on by
  default there in correct mode. A two-way band lost 20 to 188% of the rain in two test storms; now the water error is
  0.03 to 4.6% (full-depth nest: 0.03 to 4.8%). `carry_fallout = false` restores the old results; exact mode is unchanged.
- `carry_fallout = true` in a `partial_nest` table now also works with SBU-YLin (13) and NSSL two-moment (18). Off by
  default there. It is refused with Milbrandt-Yau (9): hail grew without limit at the top of a two-way band under a
  supercell and stopped the run. Use a full-depth nest there.
- **Default change:** `carry_fallout` in a `partial_nest` table now also supports WSM7 (24), WDM6 (16) and WDM7 (26), on
  by default there in correct mode. A two-way band lost 19 to 196% of the rain in two test storms; now the water error is
  0.04 to 6.0% (full-depth nest: 0.1 to 5.1%). `carry_fallout = false` restores the old results; exact mode is unchanged.
- `carry_fallout = true` in a `partial_nest` table now also works with WSM3, WSM5 and WDM5 (3, 4, 14). Off by
  default there. FORK.md lists the schemes that a partial-depth nest does not support.
- **Default change:** `carry_fallout` in a `partial_nest` table now also supports WSM6 (6), on by default there in
  correct mode. A two-way band lost 77% and 185% of the rain in two test storms; now the water error is 2.4% and 2.2%
  (full-depth nest: 0.5% and 2.8%). The band's WSM6 call then also keeps what falls in its top two levels, which WRF's
  remap deletes. `carry_fallout = false` restores the old results; exact mode and every other WSM6 run are unchanged.
- **Default change:** `carry_fallout` in a `partial_nest` table now also supports Morrison (10) and Thompson 28 and 38,
  and is on by default there in correct mode. A two-way band lost 18 to 79% of the rain in two test storms with them;
  now the water error is 0.2 to 3.1%. `carry_fallout = false` restores the old results; exact mode is unchanged. For
  schemes that are not supported the load warning now gives the size of the loss measured with WSM6 (77% and 185% of
  the rain) and names the alternative, a full-depth nest.
- Fix: the memory preflight counts the arrays of a partial-depth band (`partial_nest`), all but a few of one level. It priced the band as a
  full-depth nest: 51 MB against 57 MB really held in a small case with radiation, now 66 MB. A band that fits only
  without that memory is now refused at the start instead of running out later. No results change.
- **Default change:** `carry_fallout` in a `partial_nest` table is now on in correct mode for the schemes it supports
  (Thompson or Kessler in both, or Kessler under Thompson), so a band no longer loses the rain and ice that fall
  through its interface. Other schemes: off, with one log line saying that the water is lost. Exact mode: off.
  `carry_fallout = false` restores the old results. A resumed run keeps its checkpoint's setting unless the file
  sets the other one, which is refused.
- New: `carry_fallout = true` in a `partial_nest` table gives a partial-depth band the rain and ice
  its parent drops through the band's interface (Thompson or Kessler in both, or Kessler under Thompson). Without it
  a two-way band loses that water: 22% of the rain in a 2 h supercell and 40% in a second storm, against 1.7% in
  each with the key. Off, results are unchanged. FORK.md has the table.
- With that key a two-way Kessler band under Thompson also holds its parent's microphysics on the levels it feeds
  back, so the pair no longer goes non-finite in deep convection. Its water error matches a full-depth Kessler
  nest's (+4.4% and +10% of the rain in two storms). Without the key nothing changes.
- Fix: two places where a finaliser could land inside the code it calls back into: the multi-GPU history
  receiver could leave a lease unsent, and a dropped publication-probe response could hang its thread. Found by
  reading; neither has been seen in a run. No result changes.

- Hex partial-depth bands run the moist dycore (`config_moist_physics` on the parent and the child, no
  column physics), which was refused before. The child forms its own `qtot`/`cqw`/`cqu` below the interface;
  the parent's moisture above enters through its `theta_m` and qv's interface flux, as on WRF's partial-depth
  child. A moist side over a dry one and a moist band carrying any scalar but qv are refused by name, and
  column physics in the band stays refused. New envelope case `humid_bubble`: against the full-depth moist
  run the band's rmse is 0.19 (w), 0.20 (theta_m') and 0.23 (u) of the signal, and 0.014 for qv. Dry
  bands are unchanged word for word.
- Fix: `woof hex forecast --preflight` exited 1 on a limited-area setup that no proven class admits, while the
  forecast records that and runs. Preflight now warns and exits 0, and the run says that no recorded comparison
  covers the setup instead of printing `REFUSED`. The deck receipt tool stays strict. No result changes.
- Fix (Metal): a finished run exits at once instead of waiting for kernels being compiled ahead. One such wait held
  the GPU for about 12 minutes after a forecast had ended. No result changes.
- **Results change** for `woof fire-ideal` with firebrand spotting (`fs_firebrand_gen_lim > 0`): the landing risk
  and likelihood are now filled at each history time, as in `woof run` and WRF. They stayed zero. The landing count
  for history now covers one history interval instead of the whole run. Runs without spotting keep their words.
- WRF-Hydro opt-in: `IMPERV_ADJ = 1` runs. Fulldom's IMPERVFRAC scales the overland retention depth by
  1 - IMPERVFRAC, as WRF-Hydro does. It is graded bitwise against WRF 4.7.1's coupled `hydro/`. Before this the
  option was refused.
- WRF-Hydro opt-in: lake_option 3's persistence/level-pool hybrid and RFC reservoirs run on Route_Link reaches
  (channel_option 1/2) too, graded bitwise against WRF 4.7.1's and 4.8.1's coupled `hydro/`. Before this they ran
  only with the diffusive wave, and the reach case was refused.
- WRF-Hydro opt-in: `compound_channel = .true.` runs on Route_Link reaches (channel_option 1/2). Route_Link's
  TopWdth, TopWdthCC and nCC are read and Muskingum-Cunge routes the compound section above bankfull. It is graded
  bitwise against WRF 4.7.1's coupled `hydro/`. Before this the option was refused.
- Container images (`deploy/Dockerfile`) no longer carry the opt-in glibc 2.39 libm (LGPL) or the transcriptions of
  NVIDIA's `powf` and binary64 libm. In an image, `WOOF_GLIBC239_LIBM64=1`, `WOOF_STRICT_POWF=cuda` and
  `pixi run build-native-glibc239` are refused by name; mount the sources from a checkout to use the first two.
  Wheels never had them. No default changes.
- MPAS-Ocean, E3SM lane, GOTM add-on: `len_scale_method = 6` no longer gives NaN in correct mode
  (`woof_e3sm_gotm_length`): a parcel's rise that GOTM makes negative ends in the layer where its energy is used up.
  Only interfaces with a zero or negative rise change; exact mode keeps E3SM's words. No default change (GOTM is opt-in).
- Metal: `cupy.repeat` by one count runs on the GPU instead of the host; RRTMG's shortwave uses it for the solar
  flux of the bands. Same words; a 6 h global hex forecast takes the same time.
- WRF-Hydro opt-in: `--wrf-hydro-version wrf_481` (`[wrf_hydro] version`, `WOOF_WRF_HYDRO_VERSION`) follows WRF
  4.8.1's `hydro/`. On Route_Link reaches with lakes, a reservoir reach now passes its outflow downstream (4.7.1
  overwrites it with zero), and an empty `diversions_file` is read. The default stays WRF 4.7.1's words.
- Licences: the MIT notice of Fraunhofer IWES, for WRF's wind-farm induction and thrust lines, now ships with the
  wheels (`licenses/LICENSE-FraunhoferIWES-MIT.txt`, named in NOTICE). It was only in the source tree before.
- **Results change** (Metal, fast numerics): Morrison's reflectivity (`mp_physics` 10 and 40, without the melting
  term) is one GPU launch instead of a loop over levels. On Metal in fast numerics 3 of 7,642,018 values differ, by at
  most 2 ulp (7.5e-9 dBZ), and a call on 49x300x300 points takes 15 ms instead of 1.35 s. On CUDA (9.6 ms
  instead of 137 ms) and on Metal in strict numerics every number is the same. A point that is NaN stays NaN; its
  payload bits can differ where an input is one no air has (infinite, 1e30, 0 K, 1e-30 Pa). The model's own equations
  do not read it; output, storm-following nests and radar tools do. The host keeps the array form.
- Fix (Metal): writing into a sparse matrix's `data`, `indices` or `indptr` changes the matrix, as in CuPy.
  The write was lost without an error.
- **Results change** for a full-depth Kessler nest under a Thompson parent (`mp_physics` 1 under 8)
  with `feedback = 1`: the parent keeps its own ice, snow, graupel and ice number under the nest, at
  the start and at every feedback, and the parent's microphysics is held on the columns the nest feeds
  back. The ice was set to zero there, though Kessler carries none. New key `nest_keeps_parent_ice`
  (correct-mode finding FQ22): on in correct mode, off in exact mode, which keeps the zero. WRF has no
  such pair (it gives every domain the innermost `mp_physics`). Other pairs, one-way nests and
  partial-depth bands are unchanged. To resume an older checkpoint of a tree with a Kessler nest, set
  the key to `false` on that nest.
- **Results change** for a two-way WSM5 nest (`mp_physics = 4`) under a parent that carries graupel or hail: the
  parent keeps them under the nest, at the start and at every feedback, and its microphysics is held there. They
  were set to zero, though WSM5 carries neither. The same key, `nest_keeps_parent_ice`, controls it; exact mode keeps
  the zero. To resume an older checkpoint of a tree with a WSM5 nest, set the key to `false` on that nest.
- Fix: a nest that runs another `mp_physics` than its parent and starts from the parent's state can write
  checkpoints. They were refused with "not classified in the restart manifest".
- Fix: the multi-GPU history receiver could wait for itself if one buffer finaliser of a shared frame ran inside
  another (found by reading; no run has been seen to hang). No result changes.
- MPAS-Ocean, E3SM lane: GOTM's turbulence closures (`config_use_gotm`), an opt-in add-on in `optional/gotm`
  (`WOOF_ENABLE_GOTM=1`). It is under the GNU GPL: the combined program is subject to the GPL if you pass it on
  to others. It is in no wheel, sdist or container image; without it the option is refused by name. Word-exact
  against E3SM v3.2.0 in exact mode in 21 cases. Corrections `woof_e3sm_gotm_redi` (GOTM no longer wipes
  Redi's vertical term) and `woof_e3sm_gotm_surface` are on in correct mode. No default change.
- MPAS-Ocean, E3SM lane: Langmuir turbulence from a wave model's Stokes drift, opt-in (`config_use_active_wave`,
  `config_cvmix_kpp_use_active_wave`, `config_n_stokes_drift_wavenumber_partitions` 3, 4 or 6). Word-exact against
  E3SM v3.2.0 in exact mode, which needs `WOOF_GLIBC239_LIBM64=1`. `woof_e3sm_langmuir_calm` covers it: E3SM's
  mixing is infinite where there is no friction velocity. The opt-in glibc 2.39 transcription gains atan2.
- MPAS-Ocean, E3SM lane: Langmuir turbulence in KPP, opt-in, with waves estimated from the 10 m wind
  (`config_cvmix_kpp_use_theory_wave`, `config_cvmix_kpp_langmuir_mixing_opt`,
  `config_cvmix_kpp_langmuir_entrainment_opt`). Word-exact against E3SM v3.2.0 in exact mode. Correction
  `woof_e3sm_langmuir_calm` (on in correct mode): a cell without friction velocity has no waves; E3SM's
  boundary layer there fell to the bottom of the column. Waves from a wave model stay refused. No default change.
- Tests: the binary32 routes of GFS NSST, SAMF and SA-TKE-EDMF (`hr4` and `gfs_v17`) now have reference words,
  kept in `components/hex/tests/binary32_words/` and checked on CUDA cards of the recorded architecture
  (sm_86). No result changes.
- Warning: a two-way partial-depth Kessler band under a Thompson parent now warns when the configuration loads. Where
  cloud or rain in the band is colder than 0 °C the pair creates water and can blow up: in a supercell it went
  non-finite after 8 minutes. Set the band's `feedback = 0` there, or run the parent's scheme in the band. No result
  changes.
- Fix: the kernel warm-up prints the name and the compiler's error of a kernel it could not build, on CUDA and
  Metal, and `woof go` repeats it. It failed quietly before, and the run stopped at its first step.
- Fix: on Metal, default Thompson (mp_physics 8) and the aerosol-aware fallout (28, 38) compile for columns of
  769 to 1,024 levels. Apple's compiler crashed on them before. Shallower columns compile as they did.
- New Goddard radiation runs to 1,024 model levels. Its column arrays now sit in a device workspace above
  256 levels, and above 128 on Metal, where its kernel did not compile at 256. On CUDA, 256 levels or fewer
  still keep them per thread (1.5 KB a level): an 8 GB card runs out of memory at 128.
- WSM3, WSM5, WSM6, WSM7, WDM5, WDM6 and WDM7 microphysics run to 1,024 model levels on the WRF route (was
  256), with their reflectivity. Words at or below 256 levels do not change.
- Fix (Metal): the generated (WRF 4.4) Thompson column and UDM did not compile above 256 levels. They now run
  to 1,024 levels.
- RCON microphysics (`mp_physics = 29`) is refused by name on Metal, where its kernel does not compile.
  Without its lookup table file, `woof fetch-tables` now says what the file is and that no download exists.
- Fix: default Grell-Freitas (`cu_physics = 3`) could return NaN in columns that WRF leaves finite. It happens
  where layers are thin around the start of the downdraft: in 2 to 4 of 72 test columns with 80 layers below
  1.3 to 2 km, and from 400 evenly spaced levels. WRF's own formula overflows in these columns, and it still
  returns NaN in some of them at 400 levels or more. No other column changes.
- Fix: the RRFS physics' Grell-Freitas cumulus on hex meshes (suite `hrrrv5` with
  `config_convection_scheme = cu_grell_freitas_li`) could return NaN on thin layers in columns the native MPAS driver
  finishes, the same fault as the WRF-route fix above. In 72 real columns it happened in 2 with 95 levels, 80 of them
  in the lowest 1.3 km, and in 2 at 400 even levels. At 49 and 256 even levels no word changed. The scheme now matches
  the native driver word for word in these columns, NaN included. Two diagnostics (in-cloud fraction and
  reflectivity) follow another math library and are checked only for being finite where the native ones are. The
  scheme also runs on Metal now; before, its kernel did not compile there.
- Fix: Fu-Liou-Gu radiation (`ra_lw_physics = ra_sw_physics = 7`) wrote outside its workspace once that passed
  8 GiB: domains over about 140,000 columns at 50 levels, 88,000 at 80, 70,000 at 100 or 27,800 at 256.
  Do not trust earlier runs that large with this scheme. It now launches its columns in chunks of about
  2 GiB; words on smaller domains do not change, and wide domains need less device memory.
- Fix: on very large meshes some schemes used memory outside their arrays, because the array position was
  computed in 32-bit integers. At 55 levels the hex Kain-Fritsch scheme was affected above about 348,000
  cells and the hex Tiedtke scheme above 667,000 (383,000 and 734,000 at 50 levels; fewer with more levels).
  RRFS scalar transport, MICM chemistry, chemistry column mixing and Kain-Fritsch CuP had the same fault at
  sizes that depend on the number of species or need nearly a whole 96 GB card. Do not trust earlier runs
  that large with these schemes. Words on smaller meshes do not change.
- Hex monotonic scalar transport refuses a species pass too large for its 32-bit array positions, for example
  25 species in one pass above about 573,000 cells per GPU at 50 levels. That needs multi-GPU local time
  stepping or an override of the pass width; the message gives the way round it. The normal route already
  splits the species and is not affected.
- Fix: three schemes used memory outside their arrays on very large domains, because the array position was
  computed in 32-bit integers. Affected above (columns, at 50 / 80 / 256 levels): Deng shallow cumulus
  (`shcu_physics = 5`) 342,000 / 214,000 / 67,000; NSSL one-moment microphysics (`mp_physics = 19`)
  1.59 million / 994,000 / 311,000 and (`mp_physics = 21`) 1.95 million / 1.22 million / 381,000; GFDL Eta
  radiation (`ra_lw_physics = ra_sw_physics = 99`) 1.82 million up to 81 levels, 592,000 above. Do not trust
  earlier runs that large with these schemes. Words on smaller domains do not change.
- WRF-Chem GOCART sulfur (`chem_sets = "gocart_simple"`, `"gocart_lite"`) runs on the regional route and the
  hex mesh. Both sets were refused before because no row held the three prescribed background oxidants. The
  catalog now carries them (`backg_oh`, `backg_h2o2`, `backg_no3`, mol mol-1, not transported). They are
  filled once at the start from `cams-oxidants`, the start day's daily mean as dry molar mixing ratios, and
  kept in restarts. The oxidation step is WRF-Chem 4.8.1's (`module_gocart_chem.F` did not change from 4.7.1).
  Hex adds the cell centres to szangle and the column's cloud ice to the cloud fraction. No other set changes.
- Fix: Shin-Hong (`bl_pbl_physics = 11`) on hex meshes reads each cell's own grid spacing. Before, every cell of a
  variable-resolution mesh was mixed as if it had the finest spacing. The 4.8 generations' scheme takes its spacing per
  column, so each column keeps the native WRF 4.8.1 words at its own spacing, in exact mode too. Uniform meshes and the
  WRF route are unchanged. `shinhong_version = "wrf_461"` (one `dx, dy`) is refused on a variable-resolution mesh.
- Metal speed: the hex physics' `expf` (MYNN, Thompson and TEMPO) takes the binary32 shortcut again instead of
  software binary64. It had stopped when `glibc_flt32.cuh`'s `expf` was changed and the hex copies kept the
  older form. Same words.
- MPAS-Ocean, E3SM lane: correction `woof_e3sm_frazil_melt_heat` (on in correct mode). Frazil that melts
  again in its column takes back the latent heat it gave and no more; E3SM also adds its water's freezing
  point, which cools the ocean by heat nothing receives. Correct-mode results with
  `config_use_frazil_ice_formation` change where frazil melts, by up to 0.002 C in one layer in a 120 s
  step of the test cases. Exact mode keeps E3SM's words.
- MPAS-Ocean, E3SM lane: `woof_e3sm_pp_background` now acts with the 'constant' and 'BryanLewis' CVMix
  backgrounds too, not only the latitude-dependent one. PP shear mixing no longer cancels the
  background. Correct-mode results with `config_use_cvmix_shear` and 'PP' change: the diffusivity by up
  to 1e-5 m2/s and the viscosity by up to 1e-4 at the default settings. Exact mode keeps E3SM's words.
- Containers: an image built with `deploy/Dockerfile` no longer carries `optional/`, the opt-ins under
  other licences (WRF-Hydro, NEMO, WRF-Chem PNNL, GSI lightning, BUMP). An image built from a checkout
  before this has them. No documented container workflow uses them; one that does can mount the folder
  at `/opt/woof/optional`. The libm and `powf` opt-ins under `tools/` are still copied.
- `GPUWM_RRTMG_FAST=1` (or `WOOF_FWD_SPEED_ALL=1`) with RTE+RRTMGP is refused by name on CUDA above 191
  radiation layers, cap layers included: its fused shortwave kernel needs more shared memory than CUDA allows, so the
  solvers never compiled there. The default solvers are not affected.
- The WRF route's core path runs to 1,024 model levels (was 256): acoustic solve, RRTMGP, legacy RRTMG
  longwave, IEVA, partial nests, vertical interpolation. CUDA runs above 256 levels start again: the opt-in
  level-parallel w/phi kernel (`WOOF_ACOUSTIC_KPAR=1`) broke `acoustic.cu`'s compile there and is now left
  out, and refused by name, above 256 levels.
- Fix: on the MPAS suite route, one-card runs with `--checkpoint-hours` or `--restart-from` were refused as
  if split across cards when they used analysis nudging, WRF or MICM chemistry, `--nn`, `solar_sites` or
  `[hex_nests]` trigger looks. They run now. A resume with trigger looks is still refused, by its own
  reason: the checkpoint holds no firings. So is a resume with WRF or MICM chemistry and another timestep.
  A resumed run dates its nudging analyses from the original start, and `solar_sites` carries its open
  window and the snow on the panels.
- Fix: WRF chemistry on the MPAS suite route (`chem_opt`) stopped at the start of every forecast: it read
  the terrain from the wrong axis of the vertical grid.
- MPAS-Ocean, E3SM lane: CVMix's latitude-dependent background
  (`config_cvmix_background_scheme = 'latitude-dependent'`), which was refused. Word-exact against
  E3SM v3.2.0 in exact mode. Correction `woof_e3sm_pp_background` (on in correct mode; the entry
  above extends it to the other backgrounds): PP shear mixing no longer loses a background it never had, which left negative
  diffusivities and no background viscosity. No default change.
- Fix (Metal): WSM5 at 129 to 256 levels and WDM7 at 65 to 128 levels stopped when the run started, because
  Metal's compiler crashed on them. They now compile with their larger functions out of line.
- MPAS-Ocean, E3SM lane: tidal potential, tidal boundary and topographic wave drag
  (`config_use_tidal_potential_forcing`, `config_use_tidal_forcing`,
  `config_use_topographic_wave_drag`; all off by default). Word-exact against E3SM v3.2.0 in exact
  mode. Corrections on in correct mode: `woof_e3sm_tidal_reference_day`, `woof_e3sm_tidal_ssh`,
  `woof_e3sm_tidal_source_tracers`, `woof_e3sm_wave_drag_depth`. A caller that steps the lane itself
  runs `tides.wave_drag_init` after the first diagnostics and `tides.pre_step` before each step, and
  advances `diagnostics/daysSinceStartOfSim` after each step. No default change.
- MPAS-Ocean, E3SM lane: frazil ice formation (`config_use_frazil_ice_formation`, off by default).
  Word-exact against E3SM v3.2.0 in exact mode, in all four integrators. Correction
  `woof_e3sm_frazil_skipped_columns` (on in correct mode): a column the routine skips keeps its
  accumulated ice, where E3SM brings back the value of two steps before. A caller that steps the lane
  itself runs `frazil.pre_step` before `land_ice.pre_step`. No default change.
- Firebrand spotting: the particle compaction and the landing history (area, burn mask, risk,
  likelihood) run on parallel launches instead of one GPU thread, with the serial kernels' words.
- New correction `wdm7_rain_fall_conserves_water` (correct-mode FQ21, default on; off in exact mode).
  WRF 4.8.1's WDM7 (`mp_physics = 26`) caps the rain arriving at a level by what the level above still holds
  after it was emptied, so rain is lost. A level now receives what the level above gave up. Default WDM7
  results change. It matters for heavy rain at long steps: on idealised storm columns the loss is within 0.2% of
  the rain at 6 and 20 s steps and 10 to 14% in the heaviest column at 60 s
  (docs/wdm7_oracle_known_deltas.md).
- Partial-depth bands (`partial_nest`) run WRF's external-mode filter (`emdiv > 0`), which was
  refused. The band's column-mass tendency holds its interface flux, so it is the whole column's.
  Bands with `emdiv = 0` are unchanged.
- A Kessler partial-depth band under a Thompson parent (`mp_physics` 1 under 8) runs with
  `feedback = 1`, which was refused: qv, qc and qr are restricted, the parent's rain number is the
  reverse microphysics edge's diagnosis from the band's rain, and the parent's qi, qs, qg and ni
  stay its own, in the nest-start feedback too: that one runs before the band is truncated and wrote
  the ice-free child's zero over the parent's whole column, for a one-way Kessler band under
  `[experiment] feedback = 1` as well. Every other two-way mixed band is still refused by name. No
  default change.
- Fix: since 1.2.10 `woof hex forecast` refused every microphysics but WSM6, P3 and aerosol-aware
  Thompson at the mesh bind ("has no vertical-bound row for the hex column"), the `held_suarez`,
  `rrfs_v2_tempo_candidate` and `tempo_edmf` suites included. A scheme on the generic column seam
  is bounded by the engine's own vertical preflight again; TEMPO is held to its 256 levels at the bind.
- `physics_cell_dx = true` (hex meshes) also gives the MYNN boundary layer (`bl_pbl_physics = 5`) each cell's own
  spacing, as MPAS does. Refused with `pbl3d_opt = 1`. Off unless `true`. No default change.
- `physics_cell_dx = true` (hex meshes) also gives the subgrid gust of `sf_sfclay_physics` 1, 5, 7 and 91 each
  cell's own spacing, as MPAS does for its surface layers. Off unless `true`. No default change.
- **Changes results** on graded hex meshes: the GSL orographic drag (`gwd_opt = 3`) of the column seam reads each
  cell's own spacing by default too, in correct and exact mode. It runs in the suites `rrfs_v2_dev`,
  `rrfs_v2_tempo_candidate` and `tempo_edmf`, and where `config_gwdo_scheme=bl_ugwp_gwdo` is given to a column suite.
  With one spacing its large-scale and blocking parts were off everywhere on a mesh with 3 km cells.
  `physics_cell_dx = false` gives the old drag. Uniform meshes and the WRF route keep their words.
- **Changes results** on graded hex meshes: the YSU orographic drag (`gwd_opt = 1`) of the general column path
  reads each cell's own spacing, as MPAS's does, instead of the mesh's finest one, in correct and exact mode.
  That path is `--physics-suite arwen_mpas_column` with any `--physics` option. In a 12 h Rockies case the old
  drag's first-call stress was 4.5 times MPAS's in 12-16 km cells and the wind in the lowest 500 m there 39%
  slower; both now match. New key `physics_cell_dx`: unset is this, `false` the old drag, `true` gives the GSL drag
  (`gwd_opt = 3`) each cell's spacing too. A checkpoint with the other drag is refused by name. Named suites, uniform
  meshes and the WRF route keep their words.
- Fix (changes results): the hex column suites handed cumulus schemes a zero moisture-advection rate under
  the default `config_monotonic`, where MPAS v8.4.2 forms `(qv_new - qv_old)/dt`. `cu_physics` 3, 5, 6, 16 and
  93 now read the real rate, and the dry-theta rate its matching correction. Both are zero in a region's
  boundary zone, except in exact mode or with `WOOF_HEX_MPAS_LB1=0`. A restart from an older build reads the
  old rates for its first step. The MPAS suites, which a run with no physics named takes, already did this.
  A plain `--physics-suite arwen_mpas_column` run can pick Grell-Freitas (3) by itself, so it changes too. After
  1 h on a 5 km regional mesh the mean convective rain (interior; edge rings) goes from 0.154 to 0.176 mm and
  0.325 to 0.165 mm with 3, and with Grell-3D (5) from 0.236 to 0.245 and 4.03 to 0.27: that scheme rained up
  to 230 mm in the outermost ring before. docs/public/FORK.md has all five schemes.
- `cumulus_cell_dx` (hex meshes, off by default): Kain-Fritsch (1, 99), KF-CuP, multi-scale KF, KIAPS SAS,
  New SAS, Grell-3D and CAM deep convection read each cell's own spacing instead of the mesh's one nominal
  `dx`, as Grell-Freitas and New Tiedtke already do. New SAS needs `nsas_dx_factor = 1` with
  it and Grell-3D `ishallow = 1`. Refused in exact mode and with schemes it does not serve. No default change.
- Fix: `woof hex forecast` with a generic-seam microphysics whose coefficient tables are absent
  and cannot be staged (`mp_physics = 38` without `qr_acr_qg_mp38V1.dat`, ISHMAEL) aborted inside
  its first step. The door now stages them or refuses by name before the card is taken.
- Fix: `woof hex forecast --physics force_read_thompson=true` with `mp_physics = 38` staged a missing
  hail table all the same. It now leaves the hail tables alone and refuses by name, as the key says. A declared
  column-suite row is no longer treated as bounded by the engine's vertical preflight.
- Fix (Metal): a forecast could hang for good, holding the GPU, when Python freed a page-locked host
  block while the same thread was freeing another. The registry's lock is re-entrant now. No result change.
- The KF-CuP capped-downdraft test covers the fast default arithmetic again; since 1.2.10 it ran
  only the strict words, where WRF's bare rain flux is already 0.
- MPAS-Ocean, E3SM lane: land-ice fluxes (`config_land_ice_flux_mode` 'pressure_only', 'data',
  'standalone', 'coupled') and subglacial runoff (`config_subglacial_runoff_mode = 'data'`), both off
  by default. Word-exact against E3SM v3.2.0 in exact mode, in all four integrators. v8.4.2's
  corrections of the Holland and Jenkins transfer velocity and the ISOMIP freezing point apply in
  correct mode. A caller that steps the lane itself runs `land_ice.pre_step` before each step and
  passes `forcing` to `eddy.pre_step`. No default change.
- MPAS-Ocean, E3SM lane, correction `woof_e3sm_redi_one_level_edges` (on in correct mode): with
  `config_use_Redi`, an edge whose cells share one level gets the along-layer diffusive flux once.
  E3SM's code for the top level and for the bottom level both add it there, twice the flux any other
  level gets. **Correct mode's numbers change** where Redi runs on a mesh with one-level edges, and
  nowhere else. The lane's tracer advection refuses one-level columns through the first halo, so today
  that needs `config_disable_tr_adv`, or a one-level cell beyond that halo. `'twice'` gives E3SM's words. Exact mode is unchanged.
- `[hex_nests]` look sources from host arrays: `woof.hex.most_unstable_cape` (most-unstable CAPE and CIN
  over numpy columns) and `nest_look_dycore.updraft_helicity`. Held against the CUDA kernel's own source.
  A run on a card launches the same kernel as before.
- Hex MPAS suite route: `--physics solar_sites=FILE` and `solar_history=1` (opt-in), as on the
  WOOF column route. The per-site PV sidecar (`solar_d01_<time>.nc`) is the WRF core's window on
  the nearest cells; the solar fields join the default `output` stream. One card, RRTMG
  shortwave, fixed mesh; other run modes are refused by name. No default change.
- MPAS-Ocean, E3SM lane, correction `woof_e3sm_outside_columns` (on in correct mode): the -1e34 E3SM's
  start-up writes into the velocity below the sea bed is set to zero before the first step, with a warning
  that counts it. E3SM reads it, and a `split_explicit`, `split_implicit` or `RK4` start over a stepped
  bed gives NaN. Every start that ran before without NaN gives the same words in the water. A velocity
  that is not finite, or of 1e30 or more, is refused by name in the water and wherever else the start
  reads it. `'zero'` (opt-in) also zeroes the thickness and wind stress E3SM reads outside the water.
  Exact mode is unchanged.
- MPAS-Ocean, E3SM lane: a `split_implicit` cold start refuses, in correct mode, a velocity beside the
  water of one cell that is not finite, or is 1e30 or more, on the outermost halo's edges. Its start-up
  does not reach those edges, so the value went into the step unseen. With `config_filter_btr_mode` the
  velocity there is the given `normalBaroclinicVelocity`, which is held to the same. Exact mode is unchanged.
- Fix: a `partial_nest` tree on `woof go` stopped at its first history frame ("native history DNW has
  shape (40,), expected (28,)"): the band's vertical-coordinate words came from the root's levels.
  They are the band's own.
- Partial-depth bands (`partial_nest`) on `woof go`'s prepared domain tree write checkpoints at
  `restart_interval_s` and resume with `--restart`; they wrote none and refused the resume. The
  resumed run is the continuous run word for word (`tests/test_partial_nest_restart.py`). A WRF
  restart file is still refused with a band. Runs without a band are unchanged.
- MPAS-Ocean, E3SM lane: CVMix (`config_use_cvmix`) and KPP (`config_use_cvmix_kpp`) run in every
  integrator, word-exact against E3SM v3.2.0 in exact mode; they were refused. Carried: the 'none',
  'constant' and 'BryanLewis' backgrounds, PP and KPP shear mixing, convection, KPP's three matchings
  with the Ekman and Monin-Obukhov limits, a fixed boundary layer, and the non-local flux in the
  tendency or the implicit solve. The wave-driven (Langmuir) options, the latitude-dependent
  background and the enhanced diffusivity off are refused by name. The lane does not turn CVMix on
  by itself. No default change.
- MPAS-Ocean, E3SM lane: the active tracers' surface restoring (constant or monthly salinity),
  interior restoring, exponential decay, ideal age and transit-time distribution run in every
  integrator, word-exact against E3SM v3.2.0 in exact mode; they were refused. Correct mode decays at
  the given rate (`woof_exponential_decay`, as the v8.4.2 port). No default change.
- MPAS-Ocean, E3SM lane: the bulk surface forcing (`config_use_bulk_wind_stress` with its isotropic
  interpolation and eddy-killing correction, `config_use_bulk_thickness_flux`,
  `config_use_activeTracers_surface_bulk_forcing`) and the short-wave absorption (`'jerlov'`,
  `'ohlmann00'`, the energy fixer) run in every integrator, word-exact against E3SM v3.2.0 in exact
  mode; they were refused. `config_use_activeTracers = .false.` is refused by name; it was accepted
  and the tracers ran anyway. No default change.
- MPAS-Ocean, E3SM lane: `config_vert_advection_method = 'remap'` (E3SM's vertical Lagrangian remap)
  runs in the split-explicit, AB2 and split-implicit steps with a separate add-on; without it the
  option is refused, as before. E3SM remaps with PPR, whose licence keeps it out of WOOF: no part
  of it is in the repository or the wheels. No default change.
- E3SM ocean oracles at RKIND 4: E3SM v3.2.0's split, AB2 and RK4 steps (11 cases) and the MPAS
  v8.4.2 ocean under E3SM's coupler (5 cases), compiled with `-DSINGLE_PRECISION`. Fixtures and
  tools only; no model code changes. E3SM's split-implicit step does not compile at RKIND 4.
- MPAS-Ocean, E3SM lane: `config_time_integrator = 'RK4'` (`ocn_time_integrator_rk4`) runs,
  word-exact against E3SM v3.2.0 in exact mode; it was refused. Correction
  `woof_e3sm_filter_btr_tend` (on in correct mode, reached only with `config_filter_btr_mode`
  under RK4) takes the filtered tendency's mean over the whole column. No default change.
- MPAS-Ocean, E3SM lane: `config_disable_vel_coriolis` now takes out only the planetary vorticity, as
  in E3SM; it also dropped the momentum advection and the kinetic-energy gradient. Words change only
  where it is on. `config_use_wetting_drying` and the time-varying atmospheric and land-ice forcings
  are refused by name; they were accepted and did nothing.
- MPAS-Ocean, E3SM lane: `'split_explicit'` takes a cold start (`config_do_restart = .false.`), and
  `config_btr_solve_SSH2` (the barotropic SSH corrector) runs under `'split_explicit'` and
  `'split_explicit_ab2'`; both were refused. Word-exact against E3SM v3.2.0. No default change.
- Fix: partial-depth bands (`partial_nest`) with paired RRTMG or RTE+RRTMGP radiation (longwave and
  shortwave 4) stopped at their first radiation call ("declares supplies_surface_clearsky ... but
  returned no SWDOWNC, SWDDIRC"), on `woof go` too: the extended-column wrapper kept the driver's
  request for the surface fluxes instead of passing it to the adapter it wraps. The band's column now
  also carries the microphysics' cloud radii (`effc`/`effi`/`effs`); it held their allocation
  background, so bands whose radiation did run (RRTMG in one spectrum, another scheme in the other)
  change where that scheme reads the radii. Runs without a band are unchanged.
- `woof cell-growth` (opt-in verification): tracks convective cells in WRF output and in the `bkr` radar
  composites, regresses lifetime-maximum depth on width plus near-cloud MUCAPE, 5 km RH and 0-6 km shear
  (after Feng et al. 2026), and scores a run against radar on the width-depth slope and the narrow-cell RH
  slope. Radar depth needs a supplied echo-top field. No default change.
- MPAS-Ocean, E3SM lane: the frequency-filtered thickness (`config_use_freq_filtered_thickness`,
  z-tilde) runs in the split-explicit, AB2 and split-implicit steps; it was refused. Word-exact
  against E3SM v3.2.0 in exact mode. Correction `woof_e3sm_ab2_filtered_thickness` (on in correct
  mode, reached only with the filter under AB2) keeps the high-frequency thickness in AB2's
  recomputed thickness. No default change.
- MPAS-Ocean, E3SM lane: Redi's tendency runs in correct mode on meshes with ocean edges that have no
  level, with one-level edges at columns that carry the diagonal terms, and with one level in all
  (correction `woof_e3sm_redi_short_edges`); both modes refused them. Exact mode still does, since E3SM reads outside the column there. Meshes that ran
  before give the same words.
- Corrected-mode correctly rounded trig where only glibc's existed: E3SM's coupler flux
  (`psimhu`'s atan) and coupler interval now run in correct mode (the default) without
  `WOOF_GLIBC239_LIBM64` (0 differing words on every fixture case but the flux's diurnal COARE
  cold start: 6 words, at most 4 ulp). E3SM's orbital ocean
  albedo (`shr_orb_decl`/`shr_orb_cosz`) is ported: word-exact in exact mode with the opt-in,
  within 1 ulp in correct mode. CORE-MATH asin (MIT) is in `cr_asin_flt64.cuh`, and the
  stand-ins are `cr_trig64_g239.cuh`. Exact mode is unchanged and still needs the opt-in.
  Runs that already ran are unchanged: these runs were refused before.
- Default-word changes in correct mode (approved 2026-12-21):
  - **MPAS-Ocean RKIND 8 on a sphere.** The mesh fit's asin (`mpas_initialize_deriv_two`,
    corrected mode without `WOOF_GLIBC239_LIBM64`) moves from each backend's platform asin to
    CORE-MATH's correctly rounded asin (`cr_asin_flt64.cuh`). The mesh fit is now the same
    words on CUDA, Metal and host, and closer to glibc's.
    - On the level-3 test sphere after 10 steps (Mac host), 52,830 of 35.7M output words
      change, with the largest change relative to its field's largest word at 1.5e-12
      (`derivTwo`).
    - Against the glibc opt-in's run, the differing words fall from 51,590 to 12,304, and
      `derivTwo`'s error relative to the field's largest word falls from 1.5e-12 to 6.7e-15.
    - On the deriv_two oracle's three spheres, `derivTwo`'s error against v8.4.2 falls from
      8.2e-12 to 3.7e-15 relative (unit sphere).
  - **Ocean coupling longwave.** `extract_gfs_v17_step_fluxes`,
    `extract_noahmp_step_fluxes` and the MPAS-physics `extract_mpas_step_fluxes` take `T**4` as `(T*T)*(T*T)`, the same words on every
    backend; `T ** 4` was each array library's pow. On 268-325 K, the new words differ from
    the old on 52 % of temperatures on the Mac host (at most 2 ulp) and on 99.4 % on Metal
    (at most 577 ulp, Metal's pow). On the MPAS-physics path's skin range, 180-340 K, the share is 49.9 % on
    the host (at most 2 ulp) and 99.4 % on Metal (at most 594 ulp).
  - No pinned digest or tolerance moved; exact mode and the glibc opt-in are unchanged.
- Earth-2 analysis ensembles: opt-in `--da-inflate ALPHA` scales every member past 0 about
  the control, `x0 + ALPHA (x - x0)` (multiplicative inflation of the analysis spread, which
  measured 0.07-0.10 of the t2m error against sondes and SYNOPs). Member 0 stays bit for bit;
  the control runs first, and runs unwritten when it is not requested. It needs
  `--da-obs-thin`, `--da-obs-perturb` or `--da-background-members`; ALPHA <= 0 and ALPHA = 1
  are refused. The ensemble identity carries it only when given. No default change.
- Earth-2 noise-member batches (`--member n<seed>` with `--earth2-members`, as the WRF ensemble
  recipe binds them) start from an Earth-2 analysis (`--earth2-ic-source earth2-aida` or
  `earth2-healda-v2`, `--earth2-ic-analysis DIR`), at a whole hour or any minute. They were refused
  ("start from their hourly analysis only"). Every member starts from the one analysed state; the
  batch identity holds the analysis frames' sha256, and the member handoff keeps the minute. An
  hourly IC source still refuses a minute batch by name; analysis settings (`--earth2-obs`,
  `--earth2-amv`, `--da-background*`, `--da-obs-half-width`) reach the analyses, and the
  analysis-ensemble words are refused on a noise batch. `woof ensemble` binds the batch at a whole
  hour; its recipes still refuse a minute start. Whole-hour batches from hourly IC sources are
  unchanged (same identity, same bytes).
- `tools/earth2_da_spread_skill.py --obs-error` (opt-in): each set with an OBSPROC sigma_o also
  records `sigma_o_rms`, `spread_total` = sqrt(spread^2 + sigma_o_rms^2) and
  `spread_total_over_rmse`, the spread-skill ratio against reports that carry their own error.
  Scores without the flag are unchanged.
- `tools/earth2_da_spread_skill.py --gross-error K` (opt-in): leaves out reports with
  |O - control| > K sigma_o (WRFDA OBSPROC `obserr.txt`, FM-35 sondes, FM-12 land surface; WRFDA's
  check_max_iv uses K = 5) and records `gross_rejected` per set. Sonde u outliers up to 249 m/s had
  dominated the sonde wind RMS. Scores without the flag are unchanged.
- Fix: the Earth2Studio remedy line for the `[cyclone]` extra (WOOF_EARTH2_PYTHON or no
  managed environment) now names the packages the managed build installs for this driver's
  recipe, with cuCIM held below 26.12 (`cucim-cu13>=25.4.0,<26.12`, or the cu12 wheels on a
  CUDA 12 driver), instead of `earth2studio[cyclone]==1.0.0`, which resolves cuCIM 26.12 and
  fails every tracker call (`min_size` was removed). Extras whose substitutes come from git keep
  their `[extra]` form. No numeric change.
- Fix: `woof earth2 --storm ... --nest ... --area` checks a fresh fetch's coverage too. The
  forecast is fetched for the job `--area` (plus its half-degree halo) before the storm is
  placed, so the storm-centred parent from `cyclone-setup` could reach past it, and prep
  refused late (SourceCoverageRefusal, exit 78) after the fetch and track stages. The job
  now refuses right after setup, before prep, naming the parent's forcing area and a
  widened `--area` that covers it. Only cache reuse was checked before. No numeric change.
  The widened `--area` is offered only when the fetch door reads it back as the same box; a box
  exactly 180 degrees wide over the antimeridian (read as the opposite hemisphere), one wider
  than 180 degrees, or one crossing 0 degrees points to `--earth2-input` or a global fetch instead.
- Earth-2 analysis ensembles (opt-in): `earth2-aida` and `earth2-healda-v2` take
  `--member 0,1,...` with `--da-obs-thin`, `--da-obs-perturb` (WRFDA OBSPROC
  sigma_o) and, for AIDA, `--da-background-members` (IFS ENS member k + 1).
  `--da-obs-deny` drops observation types from every member and from one analysis.
  `--seed` sets the SeedSequence base (default from the row and cycle). Member 0
  is today's analysis bit for bit; the model is loaded once and looped. Members are
  written as `-mNNNN-f0000.nc` with WRF and hex member handoffs; `prep_handoff`
  takes a minute cycle; `tools/earth2_da_spread_skill.py` scores spread and skill.
  The two analysis rows now declare members in the hex init table.
- Fix: Earth-2 analyses (AIDA, HealDA) that read NNJA observations load earth2bufr's Rust extension
  once, before decoding starts. earth2bufr 0.1.x loads it lazily without a lock, so concurrent
  decoder threads (an off-cycle AIDA analysis reads the 06 and 12 UTC files together) could see
  `None` and fail with `'NoneType' object has no attribute 'set_num_threads_rust'`. No numeric change.
- Carries upstream WOOF 1.2.9 (1.2.8 and 1.2.9 merged on 1.2.7; recast-woof-data 1.2.9;
  engines unchanged). Only WOOF-RDA changes upstream, taken as shipped: global aircraft
  dumps, the aircraft temperature screen and a 25 m/s upper-wind gross check in
  `global_4dvar` (DEFAULT RESULT CHANGE for global analyses), rank stop, a card-sized tape
  arena, host-memory stop and `--tape-spill-dir`, word-exact dynamics reverse cuts, and the
  opt-in `sharp-acars` and `torch-4dvar`/`torch-frames`/`torch-maps` (torch extra). Fork
  deltas: the regional aircraft-profile term skips the fork builders' `acars_wis2_*` and
  `acars_prepbufr_*` files; the one-rank global run keeps its in-process path; the
  host-memory check uses `vm_stat` on macOS.
- Carries upstream WOOF 1.2.7 (1.2.5, 1.2.6 and 1.2.7 merged on 1.2.4; recast-woof-data
  1.2.7; engines unchanged: gpuwm 3.0.14, gpuwm-hex 0.7.6). Only WOOF-RDA changes
  upstream, apart from CuPy held below 14.3 and hex reading a moved work folder.
  (1.2.7) WOOF-RDA gradients repeat bit for bit by default, with no switch (upstream's
  fixed-order scatter-adds, `det_scatter.py`; user decision 2026-12-17, the one exception
  to the fork's opt-in determinism). The fork's #1318 ordered variants give way to it, and
  `WOOF_DETERMINISTIC=1` no longer changes WOOF-RDA. Also from 1.2.7: the global driver's
  default budget is 60 GiB a rank; a difference check that judges nothing fails; `4dvar`
  reads build-obs's training stations and radar window folder (a recipe naming its surface
  source still reads only that file); `--gpu` counts the visible cards. DEFAULT
  RESULT CHANGE for every WOOF-RDA `4dvar` and `fast` analysis, fork recipes
  included, taken as upstream ships it (user decision 2026-12-17):
  - corrected gradients;
  - momentum mixing differentiated in the reverse;
  - gradient-spike limiting;
  - the rain-number floor and ice-number split, and trace-rain drop numbers
    in the analysis;
  - the global driver's transport limiter differentiated;
  - `WOOF_RDA_RELEASE_LOCAL_MEMORY=1`;
  - observation times off a model step refused;
  - (1.2.6) the limiter's bounds held in the reverse (`WOOF_RDA_HOLD_FCT_BOUNDS=0`
    restores 1.2.5's behaviour);
  - (1.2.6) the global driver rejects a trial step that breaks the model.

  Fork deltas kept on top:
  - `WOOF_DETERMINISTIC=1` ordered 1.2.5's new scatter-adds until 1.2.7's fixed order.
  - 1.2.5's `vram_need` budget replaces the fork's (#1311), including for a
    direct `--phase da`.
  - A recipe that names its surface source, or MTG LI lightning, reads one
    file; others read every file, as 1.2.5 does.
  - The spherical locator is used in 1.2.5's lightning loop.
  - The fork's SoA table cache (#1299) gives way to 1.2.5's content-keyed one.

  The forecasts are unchanged.
- Earth-2: AIDA (WindBorne WeatherMesh-5c) analysis as the opt-in source `earth2-aida` (model row `aida`, kind
  `assimilation`). It starts from IFS ENS member 1 and OISST, updates every 3 h from NNJA or WIS2
  (`--earth2-obs`), and writes one global lead-0 frame in the `earth2-pl13-q-netcdf-v1` layout.
  - The update count (2 at 00/06/12/18 UTC, 3 at 03/09/15/21 UTC) puts the background on an IFS ENS cycle; other
    hours are refused. The receipt records the background, per-slot counts and the NNJA/WIS2 gap matrix.
  - CUDA 13 only, through the `da-aida` extra (weathermesh-5c git pin; torch kept at 2.14.1 by a uv override).
    Refused on Metal by name. The LGPL NCEPLIBS-bufr installer is never run; nothing enters the wheel.
  - Weights CC BY 4.0 by WindBorne Systems, Inc. (the contradictory NOTICE.md is noted in EARTH2.md).
  - No default changes. The pl13 profile's provenance lists the new model, so its digest changes.
- WRF starts at the minute from an Earth-2 analysis (`[fetch].initial_source = "earth2-aida"` or
  `earth2-healda-v2`, whole-hour boundary `source`/`cycle`, `start_time` e.g. 2026-11-05T07:40).
  - The analysis is fetched at the start's minute (`initial_fetch_request` used to spell the cycle `%H`).
  - The mapped preparation retimes the boundary series onto start + k x the source's step (still WRF's
    `interval_seconds`): each time is the linear blend of the two bracketing source times; accumulated fields
    are refused. Recorded as `initial_source.boundary_retime` in the prepared proof.
  - Refused by name: a minute start with no separate analysis, or fetched as posted (use `--whole-cycle`).
  - `woof go` and run-plan admit it: `checked_config_fetch_cycle` takes, on the WRF route, a whole-minute start
    after `cycle` + `forecast_start_hour` from an Earth-2 analysis `initial_source` (it was refused with a pointer
    to hex). The analysis composes with the hourly ERA5 donor at or before it (#1445's join).
  - No default changes: a start on the source's clock is untouched, bit for bit.
- Earth-2: forecast rows start from an Earth-2 analysis at any minute (opt-in). `--earth2-ic-source
  earth2-healda-v2|earth2-aida` (`woof earth2 --ic-source`) runs the analysis at T and at each input-history
  time (T-6 h, T-12 h). `--earth2-ic-analysis DIR` (`--ic-analysis`) adopts a finished analysis folder after
  checking its model, cycle and frame hash. The runner reads the frames through `WoofAnalysisSource`.
  - Rows the analysis cannot feed are refused by name, with the reason: missing variables, grid (AIDA's
    720 rows are never regridded to 721), needs HRRR, needs forcing, IFS-only inputs. The refusals come from
    the table (`runtime.analysis_initial_conditions`) and are checked again against the model's `input_coords`.
  - `earth2-run.json` gains an `ic_analysis` block: model, folders, frames, HealDA's `model_time` and shift,
    `time_of_day_out_of_training`. The hourly sources (era5, ifs, gfs, hrrr) still refuse a minute and name
    this route.
  - Fix: the `woof earth2` job's setup cycle token keeps the minute (`%H` dropped it; latent until now).
  - Adopted frames are opened (whole globe, every input variable); the runner checks the model's input times
    against the analyses made and selects the model's own lat/lon labels exactly. Forecast reuse and the job's
    fetch cache key on the adopted folders and their receipt hashes. `WOOF_EARTH2_ANALYSIS_PYTHON` /
    `WOOF_EARTH2_ANALYSIS_ENV` give the analyses their own interpreter (recorded in `ic_analysis`).
  - Minute times: the f8 hours-since-0001 time axis decodes 07:40 a few microseconds off; the Rust decoders
    (mapped engine, `rw_netcdf`) snap an offset within its own f64 rounding error to the whole second, and
    `WoofAnalysisSource` and the diagnostic runner use the same rule. Writers and whole-hour bytes are unchanged.
  - No default changes. Whole-hour requests, file names and receipts are unchanged apart from the table hash,
    which moves with the new table entries.
- Earth-2: `woof earth2` regional and nest jobs run at a minute from an Earth-2 analysis IC (`--ic-source
  earth2-healda-v2 --cycle 2026-11-05T07:40`): setup, fetch, prep and sim. They stopped at setup before.
  - `woof domain` and `cyclone-setup` take `--earth2-ic-source`, written as the new `[fetch].earth2_ic_source`
    hint (Earth-2 forecast sources only, a known IC name). It admits a minute `[fetch].cycle`; the WRF start
    is the cycle at lead 0. The forecast frames are at 07:40 + k x step, so nothing is retimed.
  - The minute is kept by `validate_fetch_hints`, `checked_config_fetch_cycle`, `woof go`'s fetch argv,
    readiness, `verify_handoff` (which also checks the receipt's `ic_analysis` block names that analysis),
    the cyclone fetch table, out folder and receipt (`YYYYMMDDHHMM`), and download pricing (`[:13]` read
    07:40 as 07:00).
  - Refused by name: a minute without an analysis IC, `earth2_ic_source` beside `initial_source`, boundary
    cycle/lead offsets on a minute cycle, `woof go --cycle` re-timing to or from a minute, a minute in a posted
    member set's `member_prep`. Posting-schedule matches compare the minute (`fetch.cycle_key`), not `[:13]`.
  - No default changes. The job and cyclone table write `earth2_ic_source` only at a minute, so whole-hour
    configs, job argv (healda-v2/aida included), download identity and handoff checks are unchanged.
- Earth-2: off-cycle analyses. `earth2-aida` and `earth2-healda-v2` take `--cycle` to the minute.
  - AIDA off its 3 h clock plans its background from IFS ENS member 1 leads (exact, one lead, or two
    bracketing leads blended per variable, accumulations as rates). OISST is interpolated between 12 UTC days,
    or the earlier day is held. Opt-in `--da-background gfs|woof:<folder>`, `--da-background-init`,
    `--da-background-leads` and `--da-obs-half-width`.
  - Fix: off the hour, each AIDA update reads the hourly report files overlapping its window. Earth2Studio
    1.0.0's fixed +-2 h pick dropped the 06 and 09 UTC synoptic files at 07:40.
  - HealDA v2 off its clock runs at the nearest 3 h time, with the reports moved by the same offset.
  - The receipt records the plan, the SST days, the binning and `time_of_day_out_of_training`. Frames,
    prep-arguments and `woof domain`'s `[fetch].cycle` carry the minute. WRF, hex and `woof earth2` starts at
    a minute are the next change. Known limitation: AIDA at 07:40 gains only 0.08 K in 2 m temperature.
  - No default changes: whole-hour analyses take the same inputs as before (the 06:00 gate scored as the
    pre-change run); their receipts gain the new fields.
- Hex minute starts: `woof hex regional --source earth2-aida|earth2-healda-v2 --cycle 2026-11-05T07:40
  --boundary-source gfs` starts the init and forecast at 07:40, with boundaries on the boundary source's own clock
  from its last boundary time at or before the start (`lbc --start-time` 07:00 on GFS, 06:00 on IFS; plan key
  `boundary_start_time`, minute starts only) and `--boundary-cycle` defaulting to its latest cycle at or before the
  start. `earth2-aida` gains a hex start row (an analysis, lead 0). `woof go` on hex reads
  `[fetch].initial_source` (an Earth-2 analysis row) and starts there at `[experiment].start_time`, to the minute,
  with `[fetch].source`/`cycle` as the boundaries (`checked_config_fetch_cycle(..., analysis_start=True)` admits a
  start inside the hour after cycle + `forecast_start_hour`). Refused by name: a minute start without another
  boundary source, minutes on a whole-hour source, a start lead and `--adaptive-timestep`.
  A minute start's intermediate is `MET:YYYY-MM-DD_HH:MM` and the init's met check matches the minute. The mapped
  composition (Rust engine and its Python twin) lets a minute analysis borrow the hourly surface donor's whole hour at
  or before it (`earth2_run._donor` already records the offset); whole-hour cycles stay exact.
  Whole-hour plans, file names and argv are unchanged.
- Coupled hex sea ice (X3 step B, `--mpas-ocean-sea-ice mpas-seaice`): the atmosphere takes the ice's own surface
  over the ice. Where MPAS counts a coupled cell as iced and the ice's last export holds ice, the sea-ice slot sets
  the ice part's `hfx`, `lh`, `qfx` to `-Faii_sen`, `-Faii_lat`, `-Faii_evap`, its skin temperature to `Si_t` and
  its emissivity to Icepack's 0.95, before MPAS's `xice` blend with the open water. The books gate the heat and
  water the atmosphere applied over the ice against what the ice sent (`ifrac * Faii_*`) within 2^-22, and
  E3SM's atmosphere table takes `prep_atm_merge`'s `Faxx_*`. Changes the coupled sea-ice path's numerics (it
  used MPAS's own Noah fluxes and skin temperature over the ice); without the option nothing changes.
- Coupled hex sea ice (X3, `--mpas-ocean-sea-ice mpas-seaice`) starts from the observed analysis by default in the
  corrected mode (user decision 2026-12-17): `--mpas-ocean-sea-ice-obs` unset is `default`, the WRF route's chain
  (OSI SAF, then NSIDC; `woof.ingest.sea_ice_obs.DEFAULT_CHAIN`); a start neither covers keeps the prior start
  (the atmosphere's `xice`, `icedepth` or the hemisphere prior 1 m north / 0.5 m south) with a logged note. The
  exact mode and `prior` (old name `off`) read no analysis. Before: no analysis unless named.
- Coupled MPAS-Ocean frazil under the coupled sea ice (X3, opt-in: `config_use_frazil_ice_formation = .true.`
  with `--mpas-ocean-sea-ice mpas-seaice`; still refused without the coupled ice). The ocean's books carry the
  frazil's heat, water and salt; the ice grows what the export hands it (`Fioo_frazil`, `Fioo_q`). Under BL99,
  where the member books no frazil, WOOF keeps the member's two frazil rows beside its words (`woofFrazil`).
  Energy is gated with the unclosed energy counted in the corrected mode and reported, not gated, in the exact
  mode. With the frazil on, `config_specific_heat_sea_water` defaults to E3SM's 3.996e3 (v8.4.2's Registry:
  3985) unless the namelist names it; only for coupled frazil with the sea ice. The books' unclosed energy
  (`verticalThermoEnergyUnclosed`, read only) now also counts what `init_vertical_profile`'s thin-snow and
  above-melting resets add before `einit` (deposition onto thin snow made it 3e-8 of the content); BL99's own
  check is unchanged. Without the frazil no model word changes.
- MPAS-Seaice books (corrected mode only, read-only; user decision 2026-12-16, option (b)): the vertical
  thermodynamics writes out the energy BL99 leaves unclosed (`efinal - einit - einp` per category, weighted by
  `aicen_init`) to `pools["woof"]["verticalThermoEnergyUnclosed"]`; the conservation-check member counts it
  (`woofUnclosedEnergy`, `woofAbsoluteEnergyError`) and forms the energy change from its double-double totals.
  The X3 books gate the sea ice's energy at 1e-12 of the change or 1e-15 of the content (was 1e-10 of the
  content). No model word changes; the exact mode's books are v8.4.2's alone. A corrected-mode coupled restart
  written before this change is refused by name (its member words lack the WOOF energy words).
- MPAS-Seaice correction `lateral_melt_heat` (on in the corrected mode; exact mode keeps v8.4.2's words; a
  model-state change, user decision 2026-12-16): `lateral_melt` forms the ocean heat flux from the ice and snow
  volumes before the melt, as its water and salt do. v8.4.2 uses the volumes after it, so the ocean got
  rside x (1 - rside) of the melted enthalpy and rside^2 x E left the coupled system each step. Changes only cells
  with lateral melt (frzmlt < 0); in the coupled X3 path that needs the opt-in ocean frazil, so the default coupled
  run is unchanged. Corrected-mode standalone MPAS-Seaice runs with lateral melt change.
- WOOF-RDA recipe combining GNSS radio occultation and the composite radar (opt-in; no default numeric result changes). `woof rda run --area ... --radio-occultation --composite-radar` no longer refuses: it takes the new `4dvar_area_ro_radar_ifs_2026-12-15.yaml` recipe (or its spherical twin; new lock rows), the 2026-12-14 radio-occultation recipe with `observations.composite_dbz` and w_composite / w_composite_clear 0.20 in stage 2 (0 in stage 1).
- E3SM v3.2.0 MPAS-Ocean lane, plan E2b: Redi isoneutral mixing (`woof/hex/mpas_ocean_e3sm/redi.py`, `redi.cu`):
  `ocn_tracer_hmix_Redi_init` (the 'constant', 'equalGM' and 'data' closures; the 'none', 'ramp' and 'RossbyRadius'
  tapers), the neutral slopes with the slope and surface tapers and k33 in the pre-step, the three horizontal terms of
  `ocn_tracer_hmix_Redi_tend` with the quasi-monotone limiter and `rediLimiterCount`, and k33's vertical diffusivity
  (`ocn_vmix_coefs_redi`). Word-exact in exact mode against the oracle on five new cases (`WOOF_GLIBC239_LIBM64=1`
  for `betaEdge`), whose meshes list each cell's own edges; the fixture is regenerated and the earlier cases' words
  are unchanged. A mesh whose `edgesOnCell` disagree with `cellsOnEdge` is refused by name with Redi on (E3SM's
  per-cell loops would read edges the cell is not on). Redi leaves `vmix.NOT_CARRIED` and
  `diagnostics.NOT_CARRIED`. No default numeric result changes outside the newly carried option.
- E3SM v3.2.0 MPAS-Ocean lane, plan E2a: the GM bolus velocity (the 'constant', 'N2_dependent', 'Visbeck' and
  'EdenGreatbatch' closures, the 'ramp' and 'RossbyRadius' tapers, the computed baroclinic mode speed), the
  submesoscale eddies and the mixed layer depth (`woof/hex/mpas_ocean_e3sm/eddy.py`, `eddy.cu`), computed before
  the step as `ocn_forward_mode_run` does and joined to the transport velocity, the bolus vertical velocities and
  the eddy vectors. Word-exact in exact mode against the oracle on five new cases (GM's `betaEdge` cos with
  `WOOF_GLIBC239_LIBM64=1`). The oracle now compiles `mpas_ocn_eddy_parameterization_helpers.F` and runs the
  pre-step; the fixture is regenerated (the earlier cases' `indMLD` and `dThreshMLD` only). New correction
  `woof_e3sm_eddy_mld_reference` (`'column'`: a column shallower than the reference depth takes no reference;
  E3SM carries the previous column's). Redi is still refused by name (E2b). No default numeric result changes
  outside the newly carried options.
- WOOF-RDA anywhere A10, composite radar reflectivity (opt-in; no default numeric result changes). `woof rda
  build-composite` writes the 4dvar engine's composite file from the `bkr/precipradar` OPERA, Nordic or UK composite
  (`--source auto` tries them in that order; FMI and Sweden, and areas outside Europe, are refused by name). `woof rda
  run --area ... --composite-radar` takes the new `4dvar_area_radar_ifs_2026-12-15.yaml` recipe (or its spherical
  twin; new lock rows), whose `observations.composite_dbz` term assimilates it in stage 2 through the engine's TEMPO
  reflectivity and adjoint (column maximum for OPERA, maximum below 3 km for the Nordic and UK composites; Huber
  5 dBZ, the NEXRAD clear-air rule for no echo). `woof rda coverage` lists the composites over an area. Stage-2
  weights w_composite and w_composite_clear are 0.20 (error inflated from 5 to about 11 dBZ for the composite's
  representativeness and its correlated slots; at 1.0 the term dominated J and worsened the conventional fit; pb gate:
  upper-air wind and surface fits within 5.2% of the no-composite run (22.3k against 21.2k), composite misfit still falling). The term stays opt-in.
- WOOF-RDA anywhere A9: the fast engine at the WSR-88Ds outside the lower 48. The site table adds the 16 Level II
  sites of Alaska, Hawaii, Puerto Rico, Guam, Korea and Okinawa (NCEI HOMR positions; RKJK and RODN are
  intermittent in the bucket). The new fork recipe `fast_nexrad_2026-12-15.yaml` (region `nexrad`, spherical
  locator) runs from gfs, ifs or ifs-0p1 through the hex regional door (`woof rda run --engine fast --background
  gfs`); `build-obs --mesh-receipt` takes the dealiasing first guess from the init (VAD fallback) and, off the IEM
  states, surface stations from WIS2, else PrepBUFR. Upstream's fast recipes, HRRR default and CONUS results are
  unchanged.
- WOOF-RDA anywhere A8 (the column levels and suite flags are opt-in; the one default change is the automatic
  coarse-tropics choice below): `woof rda run --engine 4dvar --column-levels
  pressure_agl` puts the water-vapour and lightning layers relative to the ground (each level's median ratio to the
  lowest level's pressure times the CONUS case's 979.7 hPa), so plateau areas (Tibet, the Andes, the ice sheets)
  run where `pressure` refuses; `build-mtg fit-wv --column-levels pressure_agl` fits in that frame.
  `--forecast-suite hrrrv5-gf` (alias `cumulus`) or `hrrrv5-ntiedtke` adds Grell-Freitas or New Tiedtke convection
  to the hrrrv5 free forecast and spin-up for coarse meshes. Both refuse upstream's recipes and unknown names, are
  recorded in the cycle receipt, and leave every recipe's default (and `CONFIG_SHA256SUMS.json`) unchanged.
  DEFAULT CHANGE, approved by the user (rda-anywhere decisions, 2026-12-13: "Grell-Freitas default for coarse
  tropics, Tiedtke also supported"): in the any-area 4dvar path, with no `--forecast-suite` and a recipe that names
  no suite or convection scheme, a mesh with cell spacing (5th percentile of dcEdge) >= 9 km and domain centre |lat| <= 23.5 degrees
  runs the free forecast and spin-up with Grell-Freitas (`hrrrv5-gf`). The receipt's `run_selections` carries
  `forecast_suite_auto` (spacing, centre, thresholds, reason). CONUS, finer or extratropical meshes and
  `--forecast-suite` and `--physics-mode exact` runs are unchanged (`--forecast-suite hrrrv5` keeps the old no-cumulus forecast).
- WOOF-RDA anywhere A6, background by date (opt-in; no default numeric result changes). `woof rda run --background
  auto` (4dvar engine, with `--area` or a fork recipe) picks the first source row valid on the run's dates among
  the recipe's backgrounds: `ifs-0p1` (from 2026-10-20 12Z), `ifs-gfs-top` (from 2024-02-28 12Z, 00/12Z), `gfs`
  (from 2015-01-15, GDEX before 2021) and `era5` (from 1940, about a week behind real time). It refuses by name
  when none is valid and when the mesh receipt was built from another row (`gfs-gdex`, `gfs-rrfs` and `era5-cds`
  are accepted for `gfs` and `era5`), and writes `background_auto.json`. `era5` is a new fork background
  (`SOURCE_ROWS` `era5`, `era5-cds`), admitted by the two any-area recipes, whose lock rows (and the config
  SHA-256 in their cycle receipts) moved. `woof rda coverage --start T [--spinup-hours H]` adds which background `auto` takes and
  which conventional observations (WIS2 from 2026-10-27, else GDAS PrepBUFR) serve the date.
- WOOF-RDA 4dvar device-memory budget (user decision 2026-12-15: 48 GB cards run the any-area recipes by default).
  Without `--max-vram-gib` the budget was a fixed 88 GiB, which on a 48 GB card sized a 52 GiB tape arena and ran
  out of memory in the TEMPO adjoint; it is now min(88, free - 3 GiB), refused (rc=5) below the recipe's floor, so
  a card with 91 GiB or more free runs as before. The budget only places the adjoint tape (pb A6000, 35,866-cell
  case: stage 2 J -16.6% at an explicit 40 GiB, -20.6% at the default 44 GiB, -20.3% in a second 40 GiB run; the
  4dvar's atomics already vary run to run). The four any-area recipes' `hardware_gates.min_vram_gib` 80 -> 40 (lock
  rows moved; stage 2 peaked at 17.6-18.2 GB). `woof rda mesh-receipt` without `--min-lbc-files` asks for 3 h of
  boundaries at the files' interval, at least 3 files (4 hourly as before, 3 three-hourly). `woof rda
  build-prepbufr` names each failed download's URL and reason, and refuses a requested kind with no file at all.
- Hex init-source table (`woof/hex/data/init-sources.v1.json`), `ifs-gfs-top` row: it now takes the surface
  geopotential from a `terrain_donor` product, as the `ifs` row does (the cycle's own step-0 `z`, or the 2024-12-03 00Z
  one for a cycle before the 2024-12-02 18Z run, which first published it), selects the pre-2024-11-12 soil records
  (`st`, `stl2-4`, `swvl1-4`), and its 00/12Z ladder stops at 240 h before the 2024-11-12 06Z run. Cycles from
  2024-02-28 12Z to 2024-12-02 used to refuse at the first lead after 0 h, for want of `z` (and their 0 h file had
  no soil or terrain); they now build. From 2024-12-03 the row reads the same records as before.
- Hex init-source table, `ifs-gfs-top` row: it now carries the `ifs` row's `snow_donor` (the same cycle's GFS
  0.25-degree WEASD at the same lead, planned only for cycles before the 2025-11-20 12Z run, which first published
  `sd`). Before it an `ifs-gfs-top` start from ECMWF open data began with no snow anywhere (SNOW = 0); the snow
  depth then takes the 100 kg m-3 substitute the table already records for IFS without `rsn`. Cycles from 2025-11-20
  12Z plan the same products as before; plain `ifs`, `ifs-0p1` (first cycle 2026-10-20) and `aifs` are unchanged.
- `ifs-0p1` pressure ladder checked against the model lids (no behaviour change): its 14 levels reach 10 hPa on every
  cycle from the first, above the hrrrv5 lid (25.9 km, about 22 hPa) and the 30 km global lid (about 12 hPa), so no
  `ifs-0p1` start extrapolates above its ladder and nothing is refused or routed; the 13-level 0.25-degree `ifs`
  ladder stops at 50 hPa until about 2026-05 (unchanged; `ifs-gfs-top` carries GFS above it). The probe is
  `tools/probe_ifs_open_data_top.py`; the row's limits say so.
- Mapped GRIB engine on macOS: it now measures available host memory (`host_statistics64`, free plus inactive pages) and
  its own resident memory (`task_info`), so GRIB objects over 64 MiB (gfs 0.25 pgrb2) are no longer refused on a Mac.
  Linux and Windows probes are unchanged.
- Earth-2: a Metal host uses a HealDA v2 analysis made on a CUDA host. Hex's own generation directory
  (`WORK_DIR/init/generation`) now reads a copied generation from where it lies, as `woof fetch --reuse-fetch`
  already does, with every frame still checked against its recorded SHA-256. Hex refuses a reused generation that
  was cropped with `--area`. No default changes: a generation read where it was made is read as before.
- WOOF-RDA anywhere A7: `woof rda build-glm --t0 ... --area ...` writes the 4dvar lightning term's flash extent
  density file (`goes<N>_glm_fed_<t0>.npz`, 10 km cells, 5-minute bins, MTG LI's schema) from GOES-East or
  GOES-West GLM L2 LCFA flashes in `bkr/geo` (`goes16-19_l2_points`, groups `glm_lcfa*`), the GLM nearest
  nadir with files in the window first; GOES-19/16 East and 18/17 West by date. The any-area recipes read it
  when the directory has no MTG LI file (MTG LI still wins where both exist); upstream's CONUS recipes read it
  as before. No GLM in view is refused by name (MTG LI, polar, or FY-4 LMI with no store over east Asia), and
  `woof rda coverage` names `build-glm` for GLM areas (GLM's 66.9 degree field-of-view limit) and lists FY-4
  LMI as seen but without a store. GLM's point stores are an exception, for GLM only, to the rule that GOES
  data comes from `bkr/geo/virtualized/` (it has no GLM product). DEFAULT CHANGES: (1) `woof rda coverage`
  judges GLM by its 66.9 degree view-zenith limit (GLM's field of view) instead of the imagers' 65 degree
  limb, so GLM rows at 65-66.9 degrees now read seen; (2) the any-area recipes (`mtg_li_lightning: true`) now read a
  `goes*_glm_*.npz` in `--aux-obs-dir` when there is no MTG LI file (before, it was ignored). Runs without a
  GLM file are unchanged.
- WOOF-RDA anywhere, A4: radio occultation and PrepBUFR for the 4dvar engine (opt-in; no default result
  changes). `woof rda run --engine 4dvar --area ... --radio-occultation` takes the new any-area recipes
  `4dvar_area_ifs_2026-12-14.yaml` and `4dvar_area_spherical_ifs_2026-12-14.yaml`, which assimilate GNSS
  radio-occultation refractivity (`observations.gnss_ro`, 1-30 km, 300 m thinning, `w_ro` 137/15) and read
  `observations.sources` (WIS2 first, then NCEP PrepBUFR/GDAS). Without the flag `--area` still takes the
  2026-12-13 recipes. `woof rda build-wis2` also writes `ro_wis2_<t0>.npz` (read over its own 180-minute window,
  apart from the other families, whose files are unchanged); new `woof rda build-prepbufr` writes the surface,
  sounding, aircraft/AMV and occultation files from GDAS dumps (NOMADS, NODD, GDEX). Upstream recipes, CONUS
  receipts and `CONFIG_SHA256SUMS.json` are unchanged.
- Earth-2: HealDA v2 observation-only analysis as the opt-in source `earth2-healda-v2` (model row `healda-v2`,
  kind `assimilation`; E2DA-1). It assimilates NNJA observations from t-45 h to t+3 h with no background, and
  writes one lead-0 frame in the `earth2-pl13-q-netcdf-v1` layout. WRF (`--initial-inputs`, or
  `[fetch].initial_source`) and hex (`earth2-healda-v2` init row, lead 0 only) take it as the initial state, with
  boundaries from another source.
  - The row refuses any forecast lead (`--hours 0` only), and refuses a cycle with no observations. It records
    per-stream observation counts in its receipt.
  - It is CUDA 13 only. On first use the managed environment adds HealDA and earth2grid from Earth2Studio's
    pinned git revisions, plus cuDF, CuPy and earth2bufr. A driver without a recipe for the extra is refused
    before anything is built.
  - The weights are OpenMDW-1.1, which hex's licence gate now treats as permissive.
  - No default changes. Other rows take the same paths; the pl13 profile's provenance lists the new model, so its
    digest changes.
- Fifteen more direct `os.sched_getaffinity` calls no longer crash on macOS (the AD record payload check, the tilestream node probe and the RRFS/bench reference scripts); on Linux they count the same CPUs.
- Hex regional ensembles take ML members (B9 ML-1). `woof hex regional --members` names a generated (Earth-2)
  row's members by the noise ids WRF uses (`n0333` = member 0, seed `first_seed + k`), takes `ROW:MEMBERS`
  items for several generated or ensemble rows (`earth2-fcn3:n0333-n0336,earth2-aifs-ens:n0333,gfs`) and
  refuses `all` on a 1,000-seed population. Members read the generated batch through the new `--earth2-input`
  (init-source and regional door, repeatable), which also takes a batch made on another host (Metal runs read
  pb-made batches). The regional door takes `--accept-licence`. ML members start from their model's own
  analysis (IFS for the AIFS rows, as WRF's do; `--earth2-ic-source` picks another). With ML members,
  `ensemble.json` carries `parent_family`, an `ml` block per member, `weights` (member-count, uncalibrated) and
  `attribution`, and so does the ensemble products receipt. Default changes (user-approved):
  - `woof earth2` with no `--ic-source` starts the AIFS rows (aifs, aifs2, aifs-ens, aifs2-ens) from IFS
    instead of ERA5 (2026-12-14). Every other row keeps ERA5; `--ic-source era5` restores the old start.
  - Hex rows under CC BY 4.0 or the NVIDIA Open Model License (aifs, aifs2, aifs-ens, aifs2-ens, atlas,
    atlas-si, gencast-mini, weathernext2, weathernext2-mini) run without `--accept-licence`, with their
    attribution recorded; `woof hex init-source --list` shows them as runnable. The WRF receipts
    (`earth2-run.json`, `earth2-batch.json`) carry the same credit line. The WRF licence gate is unchanged
    (2026-12-15).
  - A hex regional roster that mixes ML and physics members and names no physics runs every member on the GFS
    ensemble's physics (`convection_permitting`, correct mode, `hrrr-like-aerosol`) and logs it, instead of
    refusing the physics members. An all-ML roster keeps its row's physics (2026-12-15).
  - A hex regional ensemble's generated members come from one batched card job per model and cycle (every
    member and lead), not one solo inference per member and lead. Batched and solo output are not promised to be
    bit-identical (E2DA-0 recorded an FCN3 batch-vs-solo drift); on the ML-1 gate case FCN3 member 0 matched
    bit for bit (docs/public/EARTH2.md) (2026-12-15).
  - Hex regional ensemble member keys and work folders of generated rows are named by noise id
    (`fcn3-n0333`, was `m0000`) (2026-12-15).
  Rosters without ML members, and single-region runs that name none of the new options, are unchanged.
- X1: `--ocean-mode mpas-ocean` (experimental, opt-in). MPAS-Ocean v8.4.2 is coupled to the hex atmosphere on its
  own culled mesh through E3SM v3.2.0's coupler (flux path B, copy mapper).
  - New: `cull_v842` (MpasCellCuller.x, word for word), `global_init_v842` (ETOPO 2022 + HYCOM GOFS 3.1 init and
    the one-command coupled-ocean build with the cell map in the init), `seq_diag_e3sm` (E3SM budget tables on the
    device, word for word) and per-window conservation books.
  - Ian 2022 H1, 5 days on x1.40962: all 120 windows pass the conservation gate (exchange exact; heat and volume
    within 1e-12 of the change or 1e-15 of the content; salt within 1e-12 of the content) and the cold wake is
    significant (-0.24 +/- 0.063 K, 3.9 se, along the model storm's track; the pre-set -0.25 K missed by 0.01 K).
  - Opt-in: uncoupled runs are byte-identical to main (482 variables, x1.40962, 1 h).
  - MPAS-Ocean r8 on a sphere runs in corrected mode without `WOOF_GLIBC239_LIBM64=1` (correctly rounded sin/cos, platform asin; within rounding, not word-exact); exact mode still needs the opt-in and is refused by name without it. No existing default result changes (those runs were refused before).
  - Fixture fix: the cull oracle's planar inputs are now committed. They were pinned in words.json but ignored by
    `*.nc`.

- Pieced Wengert tape for the compiled hex reverse (queue item 26; no default result changes). A taped rule's
  reverse launch whose tape does not fit one allocation runs in pieces: on Metal past the MLX per-array element limit
  or 80 % of the free working set, on CUDA when the allocation fails, or at `WOOF_AD_HEX_TAPE_PIECE_GB`. A tape that
  fits stays one piece on the generated text. The pieced reverse kernels take a base thread (a load-time rewrite of
  the generated text). `DeterministicScatterStream` carries the unpieced launch's scatter chunks across the pieces, so
  the gradients are word for word the unpieced ones. Checked on the x1.40962 whole step with every rule taped, in
  64 MiB pieces, binary32 and binary64, on CUDA and Metal: 0 words differ. CUDA times 214.8 s against 219.7 s
  (binary32) and 327.5 s against 236.9 s (binary64). On Metal the compiled-reverse suite on that start goes from
  17 passed, 2 failed to all passing.
- WOOF-RDA anywhere A5: `woof rda run --engine 4dvar --area global` runs the single-device global 4D-Var
  (`native_15km_8gpu_4dvar --gpus <--gpu>`, #1204) from the front door (`woof_rda.global_run`). The mesh and its
  init come from a `woof hex global ... --stage init` work directory (`--hex-work-dir`) or `--grid-nc`/`--init-nc`
  (the init must be valid at `--start`), the observations from GDAS prepbufr and GPS-RO BUFR (`--raw-dir`, ingested
  with `obs_ingest` over T0 +- 3 h) or the ingested `global_*.npz` (`--obs-dir`). Before the launch the window's
  device memory is estimated (the GFS v17 window estimator's growth, scaled to the measured 120 km run per backend)
  and a mesh that does not fit is refused by name (rc 5) with its cells and the GiB needed and available. The run
  writes `global_cycle_receipt.json` (area, mesh, observations, J reduction, device, wall, peak memory of the
  driver process); `woof rda coverage --area global` now says the global engine runs, what it needs and the memory
  per mesh. Every regional and fast path is unchanged; the new flags are refused outside `--area global`.
  Gate (120 km x1.40962, GFS init and GDAS prepbufr + GPS-RO of 2026-12-10 00Z, 195,160 scalars, 30 min, 6
  iterations, through `--hex-work-dir` and `--raw-dir`): A6000 J -14.1% / -16.1% on two runs (Jo -18.1% / -20.2%;
  the default atomics are not deterministic), 157 s warm (501 s with a cold NVRTC cache), driver process peak
  16.7 GiB against the 17.5 GiB estimate. M3 Max (Metal): J -14.3% (Jo -16.8%), 224 s, MLX peak 13.0 GiB against the 13.0 GiB estimate.
- Earth-2: the managed Earth2Studio environment moves from 0.19.0 to 1.0.0 (`runtime.pinned_version` in
  `woof/authorities/earth2-models.v1.json`). The runners now use the 1.x interfaces: labelled DataArray fields
  and signatures, and `set_rng` for native noise. The runners are `woof/earth2_runner.py`, the two diagnostic
  runners and `tc_tracks_gpu.py`.
  - Forced models (StormCast, StormCast-CONUS) roll out through `PrognosticRunner`.
  - Generation and diagnostic frames keep the NetCDF layout the packaged profiles read. woof now writes it with
    netCDF4: time in hours since 0001-01-01, integer lead hours. 1.x's own backend writes nanosecond integers,
    which the profiles refuse by unit.
  - The `e2s-hrrr-3km` export profile names its axes `y`/`x`, as Earth2Studio 1.x does. `woof.earth2_io` is
    removed because 1.x maps a pregridded conditioning store without it.
  - Table fixes:
    - native-RNG rows seed through `set_rng`; FCN3 seeds its wrapped network's generator;
    - renamed extras (`weathernext`, `graphcast`, `interp-modafno`, `fuxi`, `stormcast-conus`);
    - `aifs2`/`aifs2-ens` now name their own extras;
    - cuCIM is held below 26.12, whose `remove_small_objects` dropped the `min_size` keyword both Earth2Studio
      releases' TC trackers pass;
    - `dlesym` is refused by name, since 1.0 removed `DLESyMLatLon`.
  - Completed runs recorded under 0.19.0 are not reused in place (their table digest differs). A receipt passed
    explicitly with `--earth2-input` is checked by model row and cycle, not by Earth2Studio version.
  - Forced rows run each member under its own seed (table seed, or the row seed and member label), so a
    member rerun alone replays its ensemble run. Batched FCN3 members still share their noise evolution after
    the first step, as under 0.19.0, where they already differed from the first step; batching stays the default.
  - The runners set `EARTH2STUDIO_DISABLE_RMM=1` unless it is already set. 1.x installs the RMM allocator on import,
    which breaks the peak-memory figure in the run receipt.
- CAMS-REG-ANT European anthropogenic inventory (opt-in, `chem_sources = "cams-reg-ant"`, beside the
  EDGAR default; `woof/chem_user_inventory.py`, `woof/data/chem/sources/cams-reg-ant.json`). ECCAD serves it
  behind a login with no API, so WOOF reads yearly NetCDF files the user places in the emission cache
  (`$WOOF_CHEM_SOURCE_CACHE` or `~/.woof/chem-sources`, under `cams-reg-ant/`) and refuses by name, at run
  start, when a species file is absent. It feeds the rows EDGAR feeds (GOCART `so2`, `P25`, `P10`; every RADM2
  `e_*` row). It has no gridded BC/OC, so `BC1`/`OC1` take none from it and its whole PM2.5 goes to the
  unspeciated rows. NOx is taken from ECCAD's NO mass to NO2-equivalent mass. Domains reaching outside
  30-72 N, 30 W-60 E are refused, with `edgar-v81` named as the way out. The inventory regrid now takes
  separate latitude and longitude spacings (EDGAR unchanged). The reader follows ECCAD's documentation and has
  not been checked against a real file.
- MPAS-Ocean ISOMIP+ Ocean0 against native v8.4.2 (plan C6c part 2; no default result changes). The run door
  admits `config_use_activeTracers_surface_bulk_forcing`. `tests/test_mpas_ocean_isomip_ocean0.py` holds the
  isomip_plus init mode on the real geometry, the ten land-ice-pressure adjustment runs and the forward run
  (10 steps on every backend, 100 on CUDA) word for word with the native `ocean_model` at RKIND 8, and gates the
  convergence of the adjustment and the melt rate (7.44 m/yr after 100 steps) on v8.4.2's own values. The ISOMIP+
  geometry is CC BY-SA 4.0 (doi:10.5880/PIK.2016.002): the test downloads it into a cache outside the repository
  and runs compass's pipeline there with the native build (`tools/mpas_ocean_native/make_isomip_ocean0.py`); it
  skips without one. Nothing derived from the geometry is committed or shipped. Two init-oracle cases cover the
  isomip_plus combinations #1285 left out: `landIcePressure` without the rx1 grid and `ssh` with it.

- Fire suppression, part 4: `woof fire-whatif`. It runs one fire case as a baseline plus N suppression
  scenarios (plan files or inline plans, with an optional resource budget checked before anything runs),
  as independent `fire-ideal` or `go` runs, and compares them against the baseline. `whatif.json` holds the
  per-frame burnt area, sensible and latent heat release and fire smoke, and the final area saved and added,
  arrival delay, and line nodes held or breached. `whatif.nc` holds the final burnt masks, arrival times and
  barrier masks per scenario. Runs with a suppression plan add the history fields `FIRE_SUPP_MASK` and
  `FIRE_SUPP_BREACH_T`; runs without one write exactly the fields they did before. README "This fork" gains a
  fire-suppression bullet.
- Fire suppression, part 3: line-building resources (`[[resource]]`: Type 1 and 2 crews, engines, Type 1-3
  dozers). Each builds a control line from an anchor along a path, starting at its arrival time, at the NWCG
  fireline production rate for the fuel model and slope under its build head. It is checked every 60 s, pauses
  while flames near the head exceed the Andrews & Rothermel working limit, and stops when the fire overruns
  the head. Restart-carried. With no resources, results are byte-identical. See docs/fire-suppression.md.
- Fire suppression, part 2: aerial drops (`[[drop]]` in the suppression plan). Coverage comes from the gallons
  over the footprint, or is given directly. Long-term retardant multiplies `r_0` by `1 - min(1, C/C_req)`, with
  C_req taken from the USDA Forest Service drop-guide table by fuel model, and at full coverage acts as a barrier
  breached above 1730 kW/m. Water, foam and gel add fuel moisture (0.4074 kg/m^2 per gpc over the fuel load),
  which goes through WRF's own fuel parameters and dries exponentially. With no drops, results are byte-identical.
  See docs/fire-suppression.md.
- MPAS-Ocean init mode: isomip_plus (plan C6c part 1; no default result changes). `init_v842.setup_isomip_plus`
  ports v8.4.2's `ocn_init_setup_isomip_plus` with `ocn_init_ssh_and_landIcePressure` (all three
  `config_iterative_init_variable` values, with and without the rx1 grid) and the interpolation module's bilinear
  and vertical interpolation. The topography comes as arrays; `stream_io_v842.read_isomip_plus_topography` reads
  compass's processed geometry file. The oracle (`run_init.F90`'s `isomip_plus` piece, the topography through
  stand-ins for MPAS's I/O layer in `stubs_io.F90`) runs four cases on a synthetic geometry, never the ISOMIP+
  file (CC BY-SA 4.0). They are word-exact at RKIND 4 and 8 on host, Metal and CUDA, and the earlier cases' words
  are unchanged. Refused: a sphere, a flux mode other than standalone or coupled, a level count other than the
  block's, a distribution other than constant, `config_isomip_plus_minimum_levels` above `nVertLevels` (v8.4.2
  reads out of bounds), and a coupled run without `effectiveDensityInLandIce`.

- WOOF-RDA 4dvar engine spin-up leg (opt-in; default results do not change): `woof rda run --spinup-hours H`
- Opt-in `WOOF_METAL_CUDA_LIBM=1` (source checkout only; NVIDIA-derived, NOTICE): woof.ad's derivative units on
  Metal compute binary64 `exp`, `log`, `pow`, `tanh`, `expm1`, `atan` and `log10` as CUDA does, so the regional adjoint's
  generated YSU, Noah and surface-layer tangent-linear and adjoint units give an RTX A6000's words. The functions are
  generated (`tools/cuda_libm64/generate.py`) from the PTX NVRTC 13.4 emits for them, one C statement per
  instruction, with the GPU's reciprocal seed (`rcp.approx.ftz.f64`) from a table the A6000 measured and the GPU's
  default NaN for invalid operations. On the A6000 the generated functions match CUDA's on every one of about 3.3G
  operands checked (not compared: `pow` of two NaNs, whose payload CUDA picks by how the calling kernel is
  compiled). A Metal replay of CUDA-recorded YSU, Noah and surface-layer steps gives CUDA's
  words in every array. Such a unit's binary64 is then soft-float in either numerics mode. Refused together with
  `WOOF_MAC_NATIVE_LIBM=1`; adjoint-test and run receipts carry a `metal_cuda_libm` block; the translation cache
  keys on the transcription's text. Off by default and in no wheel: default words do not move.
- Fire suppression, part 1 (opt-in `fire_suppression = "plan.toml"`): control lines (hand line, dozer, road, fuel
  break) as subgrid spread barriers on the SFIRE fire grid. They breach per node by Wilson (1988) breach
  probability or by the Andrews & Rothermel (1982) intensity limits. Fuel treatments reassign the fuel category;
  burnouts fire from a line. Geometry and times follow the ignition conventions. Deterministic on CUDA and Metal;
  restart-carried. With no plan, fire results are byte-identical; exact mode refuses a plan; hex refuses it like
  every fire key. See docs/fire-suppression.md.
- WOOF-RDA 4dvar engine spin-up leg (added opt-in; made the default by the next entry): `woof rda run --spinup-hours H`
  (and the runner's `--spinup-hours`, `run_full_cycle(spinup_hours=...)`) with `--background ifs|ifs-0p1|gfs`
  runs the hex forecast from the mesh receipt's init, which must be valid H hours before the window starts
  (`woof_rda.backgrounds.check_spinup_start_time`), through the window into `OUT_DIR/spinup`, inside the cycle
  lock, with the free forecast's suite and physics mode and a history every window, then takes the window's
  background from it by the `--ctrl-dir` path. Refused with `--ctrl-dir`, `--bg-beg`, `--bg-end`,
  `--restart-from`, an upstream background, or H not a whole number of windows. The cycle receipt records
  `spinup_hours`, `spinup` (init, its xtime, start, hours, control run wall time) and
  `stage_wall_times_s.spinup_forecast_s`. On the 9 Feb 2026 Northern Cape case (IFS, no DA, scored 12-18Z against MTG) a 12 h spin-up scored FSS (FCI BT <= 235 K, 31 km) 0.133 vs 0.049 for the 12Z cold start, and lightning FSS 0.416 vs 0.229; 6 h gave 0.055/0.240. A multi-case test decides whether it becomes the default.
- WOOF-RDA 4dvar: DEFAULT RESULT CHANGE. A fork background (`--background ifs|ifs-0p1|gfs`) in correct mode now
  spins up 12 h by default (`--spinup-hours` not given; `woof_rda.backgrounds.DEFAULT_SPINUP_HOURS`,
  `default_spinup_hours`). With the IFS 00Z cycle, no DA, scored 12-18Z, FSS of FCI BT <= 235 K at 31 km /
  lightning FSS at 35 km, 12 h spin-up vs the 12Z cold start: Northern Cape 2026-02-09 0.133/0.416 vs
  0.049/0.229; NE France 2026-07-17 0.136/0.228 vs 0.015/0.174; Chad Sahel MCS 2026-07-17 0.421/0.541 vs
  0.283/0.382; Zambia 2026-11-20 0.283/0.136 vs 0.087/0.144 (lightning a tie within noise). `--spinup-hours 0`
  opts out (the cold start in the window). `--physics-mode exact` keeps the cold start (an explicit H > 0 is
  allowed there), upstream backgrounds are unchanged, and `--ctrl-dir`, `--bg-beg`, `--bg-end` or
  `--restart-from` (including one `--warm-start DIR` fills in) supply the window's background, so the default
  is 0 with them; only an explicit H > 0 conflicts. Existing mesh receipts whose init is valid in the window now
  need either an init 12 h before the window (`woof hex regional --cycle C --lead-hours L`) or
  `--spinup-hours 0`; the refusal names both. The cycle receipt records `spinup_hours` (resolved) and
  `spinup_source` (`default` or `explicit`) on every 4dvar cycle; with H = 0 it is otherwise unchanged.
- MPAS-Ocean: DEFAULT OUTPUT CHANGE, limited to RKIND 8 land-level sentinels. `woof hex ocean run` at RKIND 8 now
  writes the vertical mixing's below-the-bottom tracer sentinel (`tracers(:,N+1:nVertLevels,iCell) = -1e34`, a
  default-real literal) as binary64 -1e34, as MPAS's double build does (it promotes the default real,
  `-fdefault-real-8`); it was the binary32 word widened (-9.9999998e33). Only the land levels of columns shallower
  than `nVertLevels` change; ocean values do not. The switch is `vmix_v842.DEFAULT_REAL_8`, set by the
  `woof hex ocean run` door only: the routine oracles, the hybrid ocean and the E3SM lane (Lane B) keep their words.
- MPAS-Ocean standard cases, wind-driven (plan C6b): compass's soma (32 km on the sphere) and ziso (20 km doubly
  periodic), on the compass mesh database's meshes and initialised by v8.4.2's own init mode, run word for word with
  the native `ocean_model` at RKIND 8 in exact mode: 10 steps on host, Metal and CUDA, 100 steps on CUDA, and their
  long runs (soma 10 days, ziso 12 h) to the last record; their records held as SHA-256 digests of their words
  (`words.json`). Physical checks (the plan sets none; gated on v8.4.2's own values): the wind does positive work
  on the surface flow and the surface kinetic energy grows from rest (`woof.verify.mpas_ocean_cases`). `woof hex
  ocean run` reads the `forcing_data` stream (initial_only; a time-varying input_interval is refused) and admits
  `config_use_activeTracers_surface_restoring` and `_interior_restoring` (plan C3's kernels). At RKIND 8 the
  diagnostics' missing-neighbour sentinels (`-1e34` at nEdges+1 and nCells+1) are binary64 under the same run-door
  switch (`vmix_v842.DEFAULT_REAL_8`) as the land-level sentinels above; no output field carries them, so no
  written word changes.
- MPAS-Ocean standard cases (plan C6, box cases): the compass baroclinic channel (10 km), lock exchange (0.5 km),
  overflow (10 km), internal waves (5 km) and sea mount (6.7 km), initialised by v8.4.2's own init mode, run word for
  word with the native `ocean_model` at RKIND 8 in exact mode: 10 steps on host, Metal and CUDA, 100 steps on
  CUDA, and the long runs (lock exchange 18 h, channel 15 days, sea mount 30 days) to their last record. Physical
  checks: lock-exchange front speed (0.92 of the hydrostatic theory, v8.4.2's own), RPE drift (3.0e-3 W m^-2 over 15 days) within a decade of
  Ilicak et al. (2012), sea-mount spurious |u| v8.4.2's own 0.41 m/s at 30 days (sigma levels; the plan's 1 cm/s
  is not met by v8.4.2 itself). Fixture tests/data/oracles/
  mpas_ocean_native_cases (tools/mpas_ocean_native/make_cases_fixture.py); physical metrics in
  `woof.verify.mpas_ocean_cases`.
- RRFS-producer init and boundaries (`woof hex init` / `woof hex lbc` on hrrrv5; every `woof hex regional` start on
  a producer suite): DEFAULT RESULT CHANGE. Correct-mode finding IN8: the first guess's surface level sits at the
  source ground + 2 m (T, RH, q) or + 10 m (winds) and isobaric levels at or below it are dropped, as WRF's
  real.exe does; the fork interpolated through levels IFS/GFS extrapolate below their ground. IFS has no 2 m q, so
  it comes from 2 m T and RH. On the 9 Feb 2026 Northern Cape case (IFS 00Z start, a night inversion) the lowest
  three levels start about 1 K cooler and 0.6 g/kg moister; the no-DA forecast scored 12-18Z against MTG goes from
  FSS (FCI BT <= 235 K, 31 km) 0.222 to 0.303 and lightning FSS (LI, 35 km) 0.491 to 0.479. Exact mode is unchanged.
- RRFS-producer init (`woof hex init --physics-suite hrrrv5`; every `woof hex regional` start on a producer suite):
  DEFAULT RESULT CHANGE. New `--physics-mode correct|exact` (default `correct`) and correct-mode finding IN7: the
  RUC soil moisture made from a four-layer first guess (IFS, GFS) now sums the RUC column in the rescale. The
  fork's loop (`init_soil_layers_properties`, initialize_real.F:744-747) never read `smtotr`, so it dried every RUC
  layer. On the 9 Feb 2026 Northern Cape case (IFS 00Z start, no DA, scored 12-18Z against MTG): land-mean RUC
  soil moisture 0.098 -> 0.123 (IFS 0.133); FSS (FCI BT <= 235 K, 31 km) 0.133 -> 0.222; lightning FSS (LI, 35 km)
  0.416 -> 0.491. Exact mode is unchanged (init identical variable for variable). An RDA run meant to reproduce
  upstream WOOF-RDA 1.2.4 builds its init with `--forecast-arg=--physics-mode=exact`.
- `--nn` radiation stand-ins (opt-in):
  - **Call tap.** `mode = "tap"` with `tap_target = "call"` records the radiation call itself at the
    substitute seats: the WRF LW+SW call and the hex MPAS `rrtmg_sw`/`rrtmg_lw` slots. It records the
    stand-in's inputs and every output the scheme produced. The forecast is unchanged.
  - **New inputs.** The substitute vocabulary gains the effective radii (`re_cloud`, `re_ice`, `re_snow`,
    in um) and `solcon`.
  - **Per-incident-flux shortwave.** A shortwave artefact may set `training.sw_scale = "incident"`: it
    predicts per unit incident flux and the stand-in multiplies by `solcon * coszen`.
  - **Tool.** `tools/rad_emulator.py` trains, scores against fixed gates, measures forecast drift and checks
    runners.
  - **`backend = "auto"`.** Under CUDA without PyTorch it now runs an `mlp-npz` artefact on CuPy instead of
    failing; the receipt names the runner.
  - **Results.** The hex RRTMG pair (`woof/nn/artefacts/rrtmg-hex-l55`, with `substitute.toml`; in the repository,
    not the wheel) passes every held-out and drift gate.
  - **WRF pair.** `woof/nn/artefacts/rrtmg-wrf-l49` (legacy RRTMG, 49 levels, `o3input = 2`; in the repository,
    not the wheel) passes every held-out and drift gate on Denver (March) and Edinburgh (December). It is
    trained on 45 cases and reads a new WRF-route input, `o3`: the CAM ozone climatology at the call, made by the
    seat (host latitude-time interpolation, device `ozn_p_int`). Its longwave is two seeds merged into one MLP
    (`rad_emulator.py merge`). The radiation stage runs 1.3x faster on CUDA and 3.1x on Metal. The WRF seat is no longer
    marked experimental. `rad_emulator.py ozone` writes a tap's `o3` sidecar, and `train --extra o3` reads it.
  - **Identity.** Under CUDA without PyTorch, `backend = "auto"` now records `cupy` (the runner it takes) in
    the checkpoint identity, not `torch`.

- Hybrid 4D-Var (WRFDA `var4d` with `ensdim_alpha > 0`; plan 4D.6.H4): no longer refused. `analyse(var4d=...,
  ensemble=, hybrid=)` and `woof var --4dvar` with `--ensemble-member` or `--ep-dir` take one ensemble at the
  window's start; the control vector is `[v, alpha]` then the 4D-Var blocks, and the hybrid increment goes
  through the TL model (`da_transform_vtoy.inc` 45-50). WRFDA's final analysis (`da_solve.inc` 1030-1033) leaves
  the ensemble increment out; woof adds it by default (a correction), and `Var4D(hybrid_increment="wrfda")` /
  `--var4d-hybrid-increment wrfda` is WRFDA's analysis (exact mode, gated against WRFDA 4.8.1 and 4.7.1 on a
  two-loop L1 lane with ten members). In that mode `Var4D.write_increments` (the CLI reads `&wrfvar1
  write_increments` from `--namelist`) reproduces WRFDA's side effect of that switch: loop 2's boundary values
  from the static analysis, its tendencies from the hybrid increment (`da_transfer_xatoanalysis.inc` 24-27).
  Still refused: the hybrid with `var4d_lbc`, `use_4denvar` or a list of
  ensembles. `tools/wrfda_oracle/run_4dvar.sh` gains `ENS=N`.
- The on-disk Metal translation cache (`~/.cache/woof/metal-translations`) keys on the inline-policy overrides
  `WOOF_INLINE_POLICY`, `WOOF_KEEP_CALL` and `WOOF_INLINE_NOINLINE` when one is set, and so does the loader's
  in-process cache. A run with one set used to read the translation a default run had stored (or the reverse),
  so it built MSL under a policy it had not asked for. With none set the key is unchanged: existing caches stay
  valid and default words do not move. The numerics mode (`f64` soft/df64, subnormals, contraction) and the
  per-unit policy tables were already part of the key.
- MPAS-Ocean: DEFAULT OUTPUT CHANGE. `normalVelocitySurfaceLayer` is now the top level's `normalVelocity` on every
  edge by default (new correction `woof_surface_velocity_edges = 'all'`). v8.4.2 copies it on the first nCells
  local edges only (it reassigns `nEdges` from `nCellsArray` above the copy; with APVM on it is
  `nEdgesArray(2)`, which on an unnested block can already be every edge), so the remaining edges kept stale
  words. `'v842'` and exact mode keep v8.4.2's extent, still graded word for word against the oracles. With KPP,
  its surface-layer average still rewrites the owned edges; the halo edges past them now hold the copy.
- MPAS-Ocean: `woof hex ocean run` carries v8.4.2's mixedLayerDepths analysis member
  (`config_AM_mixedLayerDepths_enable`): the temperature and density threshold and gradient mixed layer depths
  through linear, quadratic or cubic interpolation, word for word with the native `ocean_model` at RKIND 4 and 8 in
  exact mode (fixture group `mixed_layer_depths`: default and small thresholds, the three interpolations, the
  variable-resolution mesh). New correction `woof_mld_density_gradient_fallback` (`'gradient'` by default: a column
  that never reaches the density-gradient threshold falls back to its largest gradient; `'v842'` keeps v8.4.2's
  deepest filled level). New correction `woof_mld_quadratic_endpoints` (`'endpoints'` by default: the quadratic
  interpolation passes through both bracketing points; `'v842'` keeps v8.4.2's right-hand side, filled in the
  reverse of the order its inverse is built for, so the curve swaps the two points' values). No existing default
  result changes.
- MPAS-Ocean: `woof hex ocean run` carries v8.4.2's timeSeriesStats analysis member, its Custom instance
  (`config_AM_timeSeriesStatsCustom_enable`): avg, min, max, sum or sos of each real field of its output stream,
  one buffer per reference time, the reference, duration, repeat and reset windows on literal emulations of MPAS's
  clock alarms, word for word with the native `ocean_model` at RKIND 4 and 8 in exact mode (fixture group
  `time_series_stats`: each operation, two buffers with a start alarm on the variable-resolution mesh, a duration
  longer than its repeat). New corrections, each on by default: `woof_time_series_stats_first_window` (`'reset'`:
  a cold start's first window starts at its first sample; `'v842'` accumulates onto the bootstrap copy of the
  field), `woof_time_series_stats_duration_truncation` (`'duration'`: a duration longer than its repeat is
  truncated to it; `'v842'` sets the repeat to the reset interval) and `woof_time_series_stats_reset_xtime_end`
  (`'end'`: a window's first sample sets `xtime_end`; `'v842'` leaves the previous window's). The restart stream,
  months or years, and the Daily, Monthly and Climatology instances are refused. The member is new, so no existing
  default result changes.
- The generated YSU adjoint (`ysu_480_ad`) runs on Metal: its by-name refusal is removed, and the Metal
  `woof adjoint-test` gates no longer hold both YSU switches (`held_by_backend` is gone from the receipt). It
  builds in 3 s fully inlined; its 75-minute hang was the Noah tangent-linear, which `noah_column_tl` and
  `noah_column_ad` now avoid by building out of line on Metal (`INLINE_POLICY_BY_KERNEL`, about 6 s and 8 s).
  Replayed on one recorded `storm32` step against CUDA: G2 holds on Metal (YSU 4.3e-16, Noah 9.5e-16) and repeat
  runs are byte-identical. The words differ from CUDA's by Apple's binary32 libm: YSU 112k of 1.65M words, median
  10 ULP, at most 2e-10 relative, and +-2^-34 where a value cancels to exactly 0; Noah at most 1.6e-10 relative
  but for its energy-balance residual `reslin`, which cancels by construction (docs/adjoint.md, "On Metal").
- MPAS-Ocean: `woof hex ocean run` carries v8.4.2's surfaceAreaWeightedAverages and layerVolumeWeightedAverage
  analysis members (`config_AM_surfaceAreaWeightedAverages_enable`, `config_AM_layerVolumeWeightedAverage_enable`):
  the seven regions' masks and the area- and volume-weighted averages, minima and maxima, word for word with the
  native `ocean_model` at RKIND 4 and 8 in exact mode (channel, variable-resolution mesh, channel with the
  active-tracer budgets; fixture group `weighted_averages`). New correction `woof_layer_volume_max` (`'max'` by
  default: the volume maxima are the maximum of the layer maxima; `'v842'` keeps v8.4.2's maximum of the layer
  minima). No existing default result changes.
- MPAS-Ocean: `woof hex ocean run` carries v8.4.2's globalStats analysis member (`config_AM_globalStats_enable`,
  `woof.hex.mpas_ocean.analysis_v842`): its compute and output alarms, startup compute and write, output stream and
  `stats_*.txt` files, word for word with the native `ocean_model` at RKIND 4 and 8 in exact mode, on the channel,
  the variable-resolution mesh and the channel with the filtered thickness and frazil on
  (`tests/test_mpas_ocean_analysis_members.py`, fixture `tests/data/oracles/mpas_ocean_native_am`). Each
  reduction is a fixed-order loop on the GPU. New correction `woof_global_stats_land_ice_area` (`'zero'` by
  default; `'v842'` keeps v8.4.2's 0/0 land-ice averages over no floating ice). The other analysis members are
  refused by name. No default result changes.
- Opt-in native macOS maths, `WOOF_MAC_NATIVE_LIBM=1` (`woof.core.mac_native_libm`). On a Mac, woof takes Apple's
  libm on the host and Metal's own maths on the GPU instead of refusing or emulating glibc/CUDA words.
  - Host: the hrrrv5/RRFS TEMPO tables are computed locally (3,785 words differ from glibc's) instead of refused,
    and the WRF TEMPO init keeps Apple's libm fields. `WOOF_TEMPO_GLIBC_TABLES` wins when both are set.
  - Metal: the translator's `native_routes` rewrites glibc binary32 emulations (`gfk_*`, `mynn_glibc_*`,
    `glibc_*f`, Thompson-aerosol's, RRTMGP's and others) to `metal::precise::`, and binary64 libm calls take
    the df64 libm in both numerics modes, plus `f64_native_bind.h` for cosh, sinh, asin, acos, log1pf and cbrtf.
    tgamma, lgamma, erf and erfc stay vendored; binary64 `+ - * /` and sqrt keep their exact words.
  - Exact mode refuses the opt-in by name. Run receipts carry a `mac_native_libm` block, and output files carry
    `woof_mac_native_libm = "not exact: native macOS libm"`.
  - With the opt-in off, a 15 min hrrrv5 forecast on Metal is word-identical to main (every history and diag
    variable).
  - With it on, the forecast runs on a stock Mac with no table opt-in. Its RMS against CUDA (theta 4.2e-3 K,
    zonal wind 3.0e-3 m/s, qv 1.9e-6, 2 m temperature 4.2e-2 K) is that of the default Metal run (3.9e-3,
    2.8e-3, 1.8e-6, 4.3e-2).
- `woof var`: the radiance term has a device `grady`, so a device tier's CG products with radiances keep the TL,
  `grady` and AD on the GPU instead of copying the observation-space vector to the host and back each iteration
  (400,000 values: 13.8 ms to 0.13 ms per iteration on an A6000; no change on Metal's unified memory). Same
  words (`tests/test_var_radiance_grady.py`). A cost with a control block (VarBC) keeps the host route: the
  device route's TL would leave the block's contribution out. No default result changes.
- Metal facade `cp.linalg.norm` (user decision 2026-12-13, the fastest route by default): the 2-norm of a whole
  C-contiguous float64 array of 16,384 or more values is `sqrt(sum(x * x))` on the GPU, 33 to 7 ms on 44.6 M values
  (M3 Max; the WOOF-RDA fast engine's L-BFGS takes 72 a cycle, ~1.9 s). DEFAULT WORDS CHANGE: such norms on
  Metal are no longer NumPy's (OpenBLAS `dnrm2`) last bits. `WOOF_DETERMINISTIC=1`, exact mode, strict numerics,
  `WOOF_METAL_F64_HOST=1`, other arguments, and squares that overflow or underflow keep NumPy's host norm. CUDA and
  the host backend are unchanged.
- `woof var`: the radiance term's TL and AD run on the GPU when the cost hands it binary64 device arrays (the
  oracle tier and other device tiers), instead of copying the increment to the host and back
  (`woof/da/var/radiance_device.py`). Same operations without contraction, and the AD's scatter in the host's
  `np.add.at` order, so the words are the host route's on CUDA, Metal and the host backend
  (`tests/test_var_radiance_device.py`). 50,000 locations x 8 channels x 50 levels: TL 2.6 s to 6.7 ms, AD 2.4 s
  to 2.6 ms (A6000); 368 to 15 ms and 296 to 9 ms (M3 Max). An atomic scatter was measured and not taken (no
  quicker). No default result changes.
- Metal facade float64 `sum` (user decision 2026-12-13, the fastest route by default): the default is now a
  two-pass block sum on the GPU (512 blocks of 256 threads, then one block), 3.5 to 2.7 ms on 44.6 M values on an
  M3 Max. DEFAULT WORDS CHANGE: whole-array float64 sums on Metal (C-contiguous, 16,384 or more values) differ
  from NumPy's in the last bits; they are still the same on every run. `WOOF_DETERMINISTIC=1`, exact mode or
  strict numerics keep NumPy's pairwise words (#1224's route). CUDA and the host backend are unchanged.
- Metal: the CuPy facade's whole-array float64 `sum` (`cp.sum`, `.sum()`, `cp.vdot`) of a C-contiguous array of
  16,384 or more values runs on the GPU in soft binary64, in NumPy's pairwise order: the tree is laid out once per
  length (deterministic leaf sums, then a fixed-order join per depth), so the words are NumPy's
  (`tests/test_metal_facade_f64_sum.py`; NaN payloads aside). `x ** 2` on float64 is the GPU square (NumPy's own
  `square` fast path), so `cp.sum(x.astype(cp.float64) ** 2)` no longer leaves the device. WOOF-RDA fast engine,
  first cycle's DA on an M3 Max: 156 s to 109 s, and all 2,058 float64 sums checked in the run against NumPy's
  words (identical). Axis sums, strided views, `dot` and `linalg.norm` stay on the host;
  `WOOF_METAL_F64_HOST=1` keeps the host route. CUDA and the host backend are unchanged.
- One run-to-run determinism switch, `WOOF_DETERMINISTIC=1` (`woof/determinism.py`; user decision 2026-12-13).
  The default for DA and forecasts becomes the fastest route, atomics allowed. The switch selects ordered
  variants; exact mode (`GPUWM_WRF_EXACT=1`) and strict numerics force it
  on; `tests/conftest.py` and the hex battery's conftest
  set it; `woof.numerics.receipt()` and the hex numerics receipt block record it under `determinism`. No route
  reads it yet, so no default result changes.
- The compiled reverse's real-case tests (`WOOF_HEX_COMPILED_GRID`/`INIT`) start `python -m woof.hex`, not the
  renamed-away `hexcore`, so the door test failed with "No module named hexcore" on every card; the same fix in
  the two regional compiled tests and the other tests and tools that started `-m hexcore`.
  `tools/ad/compiled_reverse_forward_bytes.py` installs the backend before `import cupy` (it failed on Metal)
  and its leak check looks for `woof.hex.ad.compiled.*`, the modules that exist (it could not see a leak). The
  dycore tape pool is allocated in 8-byte words, so a 2-16 GB tape fits the MLX backend's per-array element
  limit. On Metal the x1.40962 case goes from 15 passed / 4 failed to 17 / 2; the two gather tests grow the
  tape to about 19.8 GB in one allocation, past that limit, and need a pieced tape.
- MPAS-Ocean init mode, the rx1 constraint (plan item P1c). `woof/hex/mpas_ocean/init_v842.py`
  (`init_v842.cu`) gains `vertical_grid_with_max_rx1` (v8.4.2's `ocn_init_vertical_grid_with_max_rx1`: the
  smoothing mask under land ice grown into the open ocean, the smoothed vertical stretch, each layer's bottom
  interface found and moved toward the bathymetry, `constrain_rx1_layer`'s edge loop and relaxation, the
  final columns with partial or full bottom cells) and `compute_haney_number` (`ocn_compute_Haney_number`).
  Word-exact at RKIND 4 and 8 on CUDA, Metal and host against `mpas_ocn_init_vertical_grids.F` compiled
  verbatim (new 'rx1' and 'haney' pieces of `run_init.F90`, six cases on hexagonal meshes with an ice shelf,
  culled and dry columns, `tests/test_mpas_ocean_init_parity.py`). The source's sequential edge loops run
  as per-cell gathers in edge order and the global extrema as ordered chunks, so no atomics. The
  `config_rx1_*` options are now G; `config_use_rx1_constraint` stays M (only the unported realistic
  configurations read it). The existing init fixture's words are unchanged; the oracle driver also files
  the scratch pool.
- MPAS-Ocean forward mode with `config_hmix_scaleWithMesh` (plan item P1d). The forward mode's cold
  start (`woof/hex/mpas_ocean/forward_v842.py`) now takes the maximum mesh density when
  `config_maxMeshDensity` is negative (`mpas_ocn_forward_mode.F:296-308`) and sets the three mesh
  scalings with `ocn_init_routines_compute_mesh_scaling` (the init mode's port), in v8.4.2's place,
  before GM's vectors; the split-explicit step no longer refuses the option. The forward oracle
  (`run_forward.F90`) gains the same code (the routine cut verbatim); every existing forward fixture
  regenerates word for word. Word-exact at RKIND 4 and 8 on CUDA, Metal and host over 2-3 steps on
  the split-explicit, unsplit and RK4 integrators, with the density computed and given, del2 and
  Leith momentum mixing (`tests/test_mpas_ocean_forward_mesh_scaling_parity.py`, `woof hex ocean
  verify`). With the option off the input's scalings stand, as before.
- WOOF-RDA 4dvar: the free forecast after the DA gets absolute paths. With a relative `--out-dir` (the
  README's `--out-dir run1`) it was handed `run1/lbc_debiased` and the analysis as relative paths, but the MPAS
  physics route changes into the forecast's output directory, so it failed with "no such NetCDF file" on every host.
- WOOF-RDA global 4D-Var on one device. `native_15km_8gpu_4dvar --gpus 0` runs the whole mesh in-process: a
  one-rank communicator (`LocalComm`), an identity layout and no halo exchange, with no /dev/shm and no
  cudaHostRegister. It runs on Metal or one CUDA card; two or more cards keep the `ShmComm` workers unchanged,
  and are still refused on Metal. The facade gains `cupyx.scatter_add` (`add.at` on the device, now also after
  leading full slices). On the 120 km mesh (40,962 cells) with the GDAS 2026-12-12 00Z prepbufr and GPS-RO
  (201,172 scalars), a 30 min window with 6 L-BFGS iterations cut J by 18.1% on an M3 Max (166 s, 13.0 GiB) and
  on an A6000 (108 s, 17.5 GiB); the two analyses' increments correlate at 0.996 (u), 0.955 (theta) and 0.904
  (qv). The starting qv gradient differs by 9-18% between them (other controls within about 1%); the moist
  adjoint is queued for a word-level comparison.
- WOOF-RDA 4dvar: the free forecast's history codec comes from the recipe (`model.free_forecast_history_codec`,
  default `deflate-fast` as before), like the fast engine's `history_codec`. This fork's MPAS physics route
  writes only `deflate`, so with the built-in recipes (SHA-locked, unchanged, still `deflate-fast`) the forecast
  after the DA would fail on every host; WOOF-RDA now asks the bridge's `--abi` line and uses `deflate` (same values, zlib
  bytes, with a warning) for `deflate-fast` on the MPAS physics route when `rw_mpas_stream` lacks the codec, in both the
  4dvar free forecast and the fast engine. A bridge that has the codec, and the `tempo_edmf` route, are used as before.
- WOOF-RDA 4dvar engine on Metal, first fixes. The facade gains `ufunc.at` (`cp.add.at` on float32/int32 runs
  on the device as MLX's scatter-add; other cases go through NumPy on the host) and `cupy.percentile`/`quantile`
  (host reductions, like `median`). The translator inlines `thomas_fwd_f32` in RDA's `pbl_sfclay_fwd_f32`/
  `pbl_sfclay_ad_f32`. Kept out of line on Metal, its theta solve returned NaN in every column from finite inputs.
  Inlined, theta is within 2e-4 K of the host build. CUDA is unchanged. With these, the 94,592-cell README case runs
  the 4dvar forward (26 s), the adjoint (144 s) and an L-BFGS step (J -14.2%) on an M3 Max.
- The pixi `rda`, `rda-cpu` and `rda-mlx` environments install WOOF-RDA from this checkout again. The lock had
  them on the recast-woof-rda 1.2.4 wheel from PyPI, because the feature's `dependency-overrides` entry (a
  version range, `>=0`) replaced the editable path requirement. The override now names the path. The wheel
  lacks the checkout's changes, among them the Metal device plumbing, so `woof rda run --engine 4dvar` on a
  Mac stopped at the memory check ("not detected via nvidia-smi"). `tests/test_rda_packaging.py` checks the lock.
- WOOF-RDA on Metal, phase (b): the `fast` engine. New pixi environment `rda-mlx` (base, gpu, mlx, rda,
  freethreaded). RDA's GPU tests pass on Metal (245 passed, 2 skipped). Seeded operator words on the kansas12 init (367,290
  per field), strict numerics (`GPUWM_NUMERICS=strict`; CUDA without fast math, `--fmad=false`): B,
  continuity forward/adjoint and the 3-step trajectory forward/adjoint are identical to CUDA's word for word;
  TEMPO's Z and gradients differ by at most 9 ulp (the libm calls powf, log10f and cbrtf). The README fast
  cycle (94,592 cells, 59 levels, two DA windows, a 2 h forecast, `--skip-render`) ran end to end on an
  M3 Max: total 2,768 s; DA 149 s + 218 s; forecasts 376 s + 383 s; polish 214 s; 2 h forecast 1,420 s;
  peak 24.8 GiB. An A6000 took 1,137 s (DA 50 s + 63 s; forecasts 226 s + 242 s; polish 42 s; 2 h forecast 502 s;
  25.8 GiB). Fast numerics: the analyses differ from CUDA's (rms theta 0.039 K, u 0.086 m/s). Fixes this
  needed went in as #1188 (facade 0-d results), #1193 (RRFS prep uncontracted) and #1198 (translator
  reference-to-pointer-array parameters). Not yet on a stock Mac: the hrrrv5 TEMPO tables are refused
  on macOS (the run used glibc-computed tables through a debug shim). Also the host's float64 reductions
  make Metal DA 3x CUDA's. CUDA is unchanged.
- Metal: a reference-to-array-of-pointers parameter (`float* const (&xs)[N]`, RRFS TEMPO's fast-numerics
  `tempo_fsed`) now spells its pointers in the space of the local pointer arrays its calls pass
  (`device float* const thread (&xs)[N]`); before, it was `thread float* const (&xs)[N]` and the hrrrv5 TEMPO
  warp unit (v3.0.3 and v3.2.5) did not compile under fast numerics. Calls passing arrays of pointers in
  different spaces are refused by name.
- Metal: the RRFS (hrrrv5) route's MPAS_to_physics preparation translates uncontracted, as the v8.4.2 route's
  does. `StrictPhysicsKernelCache` binds the carrier maths into the source and now registers the bound text
  (`uncontracted_derivative`); before, `validate_prep_v841_f32` refused every hrrrv5 forecast's first step on
  Metal, including WOOF-RDA's fast engine. CUDA is unchanged.
- Metal and host facade: NumPy-scalar results of host-routed calls (`cupy.linalg.norm`, `det`, ...) come back
  as 0-d device arrays, as CuPy's do, so `.get()` and `.item()` work on them (WOOF-RDA's solvers call
  `float(cp.linalg.norm(g).get())`). Values are unchanged; CUDA is untouched.
- `woof var --4dvar` with the forecast runs on a Metal Mac (plan item 4D.6.M4 step 1): the door reruns the
  command in a host-backend child process (CPU binary64 forecast, window and minimisation) instead of refusing.
  The host facade now reads free memory on macOS (`vm_stat`), so a domain state is admitted there. The CLI's L0
  and L1 WRFDA gates accept `WOOF_TEST_VAR4D_BACKEND=mlx`.
- Metal: the CuPy facade's float64 elementwise operations (`add`, `subtract`, `multiply`, `divide`, `square`,
  `negative`, `sqrt`, the six comparisons) and float32->float64 `astype` run on the GPU through the translated
  soft binary64 (the facade's `ElementwiseKernel`) instead of NumPy on the host. Words are NumPy's
  (`tests/test_metal_facade_f64_device.py`: 0 mismatches over random, subnormal, signed-zero, infinite and
  NaN inputs, NaN payloads aside); three operations on 1 M values went from 9.9 ms to 0.7 ms on an M4. `WOOF_METAL_F64_HOST=1`
  keeps the host route. CUDA and the host backend are unchanged.
- `woof var --tier auto` picks the oracle tier on Metal too (it kept the reference tier there because the
  oracle tier's one-thread soft-binary64 dot was slower than NumPy; this supersedes that part of the
  `--tier auto` entry below). With the serial sum on the host (#1181), the GR-V3 radiance + VarBC case's
  minimisation on an M4 takes 3.0-4.1 s on the oracle tier against 6.1 s on the reference tier, with the same
  words (`tests/test_var_tier_auto.py` now asserts the pick on Metal as on CUDA). 4D-Var, a hybrid or 4DEnVar
  run on Metal (not measured there), the host backend and no device keep the reference tier.

- WOOF-RDA on Metal, phase (a): backend plumbing. New `woof_rda/device.py` answers which device RDA runs on
  (`woof.backend.requested()`; CUDA when woof's backend module is absent) and sizes it. On CUDA every nvidia-smi
  query (doctor, the `fast` driver's free-VRAM admission and peak monitor, the `4dvar` runner's peak monitor) runs
  exactly as before. On Metal: one GPU, index 0, `compute_cap` `metal`; free = the recommended working set less MLX's
  active memory, capped by the host's available pages (`vm_stat`); used = MLX's active memory in the process. Refused
  on Metal by name (rc 3): a two-card `fast` run, `ShmComm` (the /dev/shm pinned-DMA halo communicator),
  `run_distributed_phase_da` and the 8-card native 15 km global driver. Card-free tests in
  `recast-woof-rda/tests/test_device_backend.py`.
- `woof var` oracle tier: WRFDA's serial dot product (`wrfda-serial`) forms its products on the device and adds
  them on the host in index order (`np.add.accumulate` into a reused page-locked buffer) instead of with one
  device thread; a dependent chain of binary64 adds is latency-bound, and a CPU core runs it about 6x faster
  even with the copy (12.3 M values on pb: 630 ms to 101 ms, same word). 9 Feb 2026 d01 with SEVIRI, oracle
  tier on pb: minimisation 18.3 s to 7.6 s, `woof var` 37.1 s to 27.7 s; increment file, VARBC.out and log
  byte-identical. `WOOF_VAR_SERIAL_DOT=device` keeps the kernel. `docs/var.md`.

- `woof var` parses with its own parser (`cli.build_parser(var_only=True)`, as `render`, `preset`, `run`, `go` and
  `race` already do) instead of registering every door. The full surface's `domain` help alone loads and
  validates every source mapping. Importing the CLI and building its parser went from 1.58 s to 0.33 s on pb,
  and `woof var --help` from 1.45 s to 0.55 s on the Mac. The `var` subcommand's help and arguments are the full surface's
  (`tests/test_cli_var_parser.py`).

- MALI calving-front restoration (`calving_v842.restore_calving_front`) gathers the restored cells' six
  thermal fields, runs the linear temperature initialisation and scatters them back on the device. Before, it
  copied the restored mask, the thickness and all six fields to the host and the fields back up on every
  step that restores (about 14 MB down and 13 MB up per step at 200,000 cells and 6 levels in single
  precision); now on CUDA only the restored-cell count reaches the host (on Metal the facade's
  `flatnonzero` still reads the mask). pb A6000, 200,000 cells: 19.1 ms to 0.9 ms
  per restore (r4), 20.3 ms to 4.2 ms (r8); the forward-Euler step's outputs are word-identical.

- `woof var` oracle tier: the analysis increment `xa` comes from the device `U` (`DeviceU.apply`, the reference
  `U`'s words) instead of rerunning the host reference transforms on the solution. 9 Feb 2026 d01 (98x98x256,
  SEVIRI + VarBC) on pb: that step 11.7 s to 0.1 s; increment file, VARBC.out and log byte-identical.
  `tests/test_var_transforms_gpu.py::test_oracle_analysis_increment_is_xa_from_cv` checks the words (cv5, cv7)
  on CUDA and Metal. The production tier and the hybrid keep the host transform.

- Internal: `woof.ad.gfs_v17.check` computes the finite-difference rounding allowance
  (`max(64 eps |y|, 2 x measured rounding) / h`) in one helper, `_allow`, at four of its five sites (the fifth,
  Richardson's `(q2 x allowance) / h`, keeps its own order). No gate result changes.

- CUDA process start: `woof.kernel_pack` keeps a decompressed copy of each `.xz` kernel pack under
  `WOOF_KERNEL_CACHE/pack-plain/` (keyed by path, size and mtime; newest 8 kept, ~250 MB for the CUDA 13 packs)
  and reads it instead of decompressing again. Loading the prebuilt kernel packs went from 5.7 s to 1.8 s per
  process on pb (every `woof` CUDA process, e.g. each `woof var` of a cycle). Entry digests are still checked on
  every read; `WOOF_PACK_PLAIN_CACHE=0` turns the copies off. `docs/kernel_packs.md`.

- `woof var` radiances: `radiance.locate` places a scene's pixels with `LambertWRFDA.llxy_array`, WRFDA's
  `llxy` over arrays with the same binary64 operations, its `tan`, `**` and `sin`/`cos` from the new
  `woof.core.crmath_vec`: double-double evaluation with an error bound and Ziv's rounding test, and
  `woof.core.crmath` itself for any element the test cannot settle (or out of range), so every word is
  crmath's correctly rounded one. GR-V3 (2.6 M ABI pixels near the domain, Mac CPU): analysis setup 552 s
  to 26.5 s. 9 Feb 2026 d01 with SEVIRI on pb: locate 53.4 s to 0.5 s, the whole oracle-tier `woof var`
  124 s to 50 s; increment file, VARBC.out and log byte-identical. `tests/test_crmath_vec.py` compares
  words with crmath and the per-point `llxy` (both hemispheres, `locate`); a soak of 300,000 arguments
  per function and 100,000 scene pixels found no difference.

- `woof var --tier auto`, the new default: the oracle tier (device binary64 with WRFDA's serial dot product,
  the reference tier's words) on a CUDA device, the reference tier otherwise, with one stderr line naming the
  choice and why (`var: --tier auto: reference (4D-Var's observation term has no device tier)`; Metal, the host
  backend and no CUDA device likewise). On Metal the oracle tier's soft binary64 is slower than NumPy (GR-V3
  radiance + VarBC case, 20 iterations: minimisation 6.5 s reference, 45.4 s oracle), so `auto` keeps the
  reference tier there; on CUDA the same case's minimisation is 17.4 s reference, 10.5 s oracle. On pb's 9 Feb 2026 d01 case (98x98x256, SEVIRI + VarBC) the oracle tier's minimisation
  is 28.5 s against the reference's 263 s with byte-identical log, increment and VARBC.out. The bundle's
  recipe records the tier that ran. `--tier reference|oracle|production` are unchanged.
  `tests/test_var_tier_auto.py` gates the words (log, `cvt`, `xa`, WRF fields, VarBC coefficients) on
  GR-V3 (`WOOF_GRV3_DIR`) on CUDA and Metal.

- `woof var` reference tier speed-up, same words: `vptox`/`vptox_adj`'s `reg_psi_t` balance and
  `vvtovp_adj` run one array operation per level (each output word still sums its terms in WRFDA's
  order, in place over contiguous coefficient slices), and `LambertWRFDA.llxy` computes its two
  true-latitude factors once per projection and sin/cos of one argument from one correctly rounded
  series (`crmath.sin_cos`). 9 Feb 2026 d01 (98x98x256, 355 obs with SEVIRI and VarBC) on a loaded pb:
  minimisation 446 s to 263 s; the CG log, increment file and VARBC.out are byte-identical. Witness
  tests keep the old loops (`tests/test_var_reference_loops.py`).
- WOOF-RDA contract guard (plan item I2): `tests/test_rda_contract.py` scans every file of `recast-woof-rda/woof_rda`
  for the `woof.*` names it imports and calls (private ones included: `_BufToken`, `_DiskSnap`,
  `_FWD_BRANCH_OUT_INDICES`, `NOOP_KERNELS`, `canonical_kernel`), resolves each on the live `woof`, binds every call
  site against `inspect.signature`, checks the shape RDA reads of the private names, runs RDA's own
  `verify_pinned_hexcore` (the strided-RK kernels of `require_hex076_strided_rk`) and imports every `woof_rda`
  module where cupy allows. It runs without cupy or a card, and on pb. Added to the `test-rda*` tasks. Finding:
  `LINEAR_NO_PRIMAL_KERNELS` and `_gather_kernels` do not exist in `woof.hex.ad.compiled.engine` (nor upstream 1.2.4);
  RDA imports them under `try/except ImportError`, so it runs on fallbacks (empty set, no gather table). The guard pins
  them absent and fails the day one appears.
- WOOF-RDA packaging on the fork (plan item I1, no engine code). New pixi feature `rda` installs
  `recast-woof-rda/` editable from the checkout (source only, user decision D10: the fork builds and publishes no
  RDA wheel; `recast-woof-rda/woof_rda/VERSION` and its `recast-woof==` pin stay equal to the root version, held by
  `tests/test_rda_packaging.py`). Environments `rda` (default's GPU stack + RDA) and `rda-cpu` (cpu + RDA); conda-forge
  `eccodes` supplies the library the PyPI binding cannot carry on free-threaded builds. Tasks: `pixi run -e rda-cpu
  test-rda-host` (`CUDA_VISIBLE_DEVICES= WOOF_BACKEND=host`, no card) and `pixi run -e rda test-rda`, over
  `recast-woof-rda/tests` and `tests/test_rda_door.py`. `test_sigterm_mid_cycle_cleanup` now runs its child from the
  temp dir (`python -m woof.hex.cli` puts the cwd first on `sys.path`, so from the repo root the child was the real
  `woof`, not the test's stand-in). The upstream `publish-rda.yml` is kept unchanged and inert on the fork: a published release
  starts it, but it proceeds only for a `vX.Y.Z` tag (fork releases are `metal-v*`, which stop at its tag check)
  and its PyPI trusted-publisher binding is `recastsystems/woof/publish-rda.yml`, so no upload from this repository
  is accepted; the fork publishes nothing to PyPI from Actions. CI lanes for these tasks
  are a separate CI PR.
- A nest born late from its parent (`start_from = "parent"`) no longer forces its parent off `[tiles]`:
  `refuse_streamed_parent_birth` refuses only a streamed child, and the birth copies a streamed parent's host
  store onto its resident state before the interpolation (a resume's second birth skips the copy; it needs only
  setup arrays). Wiring tests in `tests/test_go_delayed_activation.py`. Not yet run on a card.
- tslist station files: a row whose coordinate is misaligned with WRF's fixed columns (a sign or digit in the
  separator column 32 or 40) is refused with the column named, instead of being read with the sign dropped.
  That misread put a southern-hemisphere station outside every domain, so a configured `tslist` wrote no `.TS`
  or profile files and said nothing. A station a domain does not contain is now named in a warning (and a
  domain with none says it writes no tslist files). New contracts in `tools/tslist_bridge/tests/contracts.rs`
  and `tests/test_tslist_stations_written.py` (root and a 3:1 nest, all eight files).
- E3SM v3.2.0 MPAS-Ocean split-explicit step on the device (plan item E0b).
  `woof.hex.mpas_ocean_e3sm.split_step` runs `ocn_time_integrator_split` ('split_explicit') with E3SM's
  divergences from v8.4.2: min/max-level loop bounds and `ocn_mesh` halo counts, the three edge thicknesses,
  stage 1's vertical transport before the momentum tendency, the mid-step partial diagnostics, E3SM's
  tendencies (`mpas_constants` gravity, `rho_sw`, zeroing over the owned-plus-halo rows only, the wetting
  factor, the runoff and removed fluxes always zeroed), E3SM's monotone tracer advection, the implicit
  vertical mixing on the mean and drag edge thicknesses, and the coupler means with
  `avgTotalFreshWaterTemperatureFlux`. Word-exact in exact mode against the oracle on all 257 fields.
  New corrections: `woof_e3sm_ri_unset_levels` (`'fill'`: a `RiTopOfCell` level no edge reaches keeps 100;
  E3SM writes 100/1e-12) and `woof_e3sm_vmix_bottom_interface` (`'zero'`: the coefficients' bottom
  interface is zeroed; E3SM leaves the previous value). The oracle's stream now carries MPAS-sized halo
  tables (the first fixture's edge table was one short, so E3SM read `nEdgesHalo(4)` out of bounds); the
  fixture is regenerated. What the lane does not carry is refused by name.
- Kessler as an option in the urban LES leaf. The innermost domain may set `mp_physics = 1` while its parents
  keep Thompson (1.3x on CUDA, 1.6x on Metal for the 10 m leaf, inside the noise floor for a nearly dry case;
  docs/dev/URBAN-LES-SPEED.md). A full-depth leaf takes the MP8 -> MP1 edge of the mixed-edge matrix (qv, qc
  and qr mapped, ice and numbers dropped), two-way or one-way. A partial-depth band of another scheme runs
  one-way when its edge maps every species name for name, and its receipt names the edge
  (`partial-nest-band:one-way:<policy>`). A two-way mixed band, or a pair whose edge diagnoses a species, is
  refused by name. Thompson in the leaf stays the default (`tests/test_urban_les_kessler_leaf.py`).
- No float64 atomic add on either backend in the GFS v17 radiation adjoint's binary64 sweep or in the LTS interface
  receipt sums; both now add in one fixed order, the same on CUDA and Metal. `gad_sweep`
  (`gfs_rad_rev.cuh`) keeps each leaf term in its tape node and counts it per input with an int atomic.
  An integer scan, a scatter and one thread per input then add the terms into the adjoint in key order:
  thread ascending, node descending, a's parent before b's. That is one thread sweeping the threads in
  turn, so on CUDA a gradient's bytes now repeat run to run. The multi-card LTS guard and cap kernels
  (`lts_guard_keep`, `lts_cap_keep`) and the one-card interface kernels write per-element sums. These are
  folded on the card in chunks of 1,024 in index order, then chunk by chunk (`lts_fold_chunks`,
  `lts_fold_tracers`); Metal's host fold and CUDA's float64 atomics are gone. The multi-card counts use
  the 32-bit carry count that Metal already used for one card. The named Metal refusal of the AD twin
  (`atomicAdd(f64)` in `gad_sweep`) is removed. Its gradient tests stay held on Metal until a Metal gate
  passes. The binary32 twin's `gad_f32_sweep` still adds with float atomics.
- Metal: binary64 `cosh` and `sinh` in the vendored libm (`woof/backend/translate/vendor_libm64.cuh`,
  from `tools/vendor_libm64.cuh.in`): transcriptions of Rust libm 0.2.16's `cosh.rs`, `sinh.rs` and
  `expo2.rs` over the vendored `exp` and `expm1`, in both numerics modes, graded against the Rust crate
  by `tools/vendor_libm64_grade.py` (CUDA keeps libdevice's words). The AD reach units `tc_spray` and `tc_waves` (binary64 `cosh`) are no
  longer refused on Metal.
- Metal: woof.ad units whose `RevVar` values live in device memory now translate and build. The samf
  chain and cnvc90 twins, the GFS v17 sea-ice twin (`sice_tl`/`sice_ad`) and the generated YSU adjoint
  `ysu_480_ad` hold `&tape` in a device workspace, which Metal cannot do with a thread-local tape. The
  translator gives such a kernel-local tape a per-thread device slot (`slot_locals`: a module global
  `__woof_slots_<kernel>` the loader grows per launch; CUDA source unchanged). It also gives a slotted
  struct's methods their device-`this` copies, passes a dependent `*this` on as a device reference,
  and returns `*this` in the object's own space from out-of-line operators and member templates.
  The YSU adjoint now translates, but it stays refused on Metal: its build (about 1 MB of MSL, like the
  generated `noah_column_tl`) did not finish in 75 minutes on a cold Metal cache, so it has no Metal run yet.
- E3SM v3.2.0 MPAS-Ocean oracle and the E3SM ocean lane's skeleton (plan item E0a). `tools/e3sm_ocean_oracle`
  compiles E3SM 648b167b7f's `ocn_time_integrator_split` and every forward-mode module it reaches verbatim
  (E3SM's cpp switches, the registry parser's `config_*.inc`, sources pinned in `SOURCES.sha256`) and runs one
  step or `ocn_meshCreate` alone; fixture `tests/data/oracles/e3sm_ocean_split_step`. `woof/hex/mpas_ocean_e3sm`
  holds E3SM's 482 namelist defaults, the `ocn_meshCreate` rederivation (word-exact against the oracle), the
  constants and a `split_step` that refuses until E0b ports it. New correction `woof_e3sm_framework_constants`:
  E3SM's unsuffixed framework literals (gravity, pi, omega, rv) are binary32 words widened to r8 (`'e3sm'`, exact
  mode); correct mode reads them at double precision (`'r8'`). The shared `tools/mpas_ocean_oracle/stubs.F90`
  gains E3SM's pool and timekeeping entry points; every non-CVMix v8.4.2 ocean fixture regenerates byte for byte.
- CMORPH CDR precipitation loader (`woof.obs.cmorph`): three rows of the `rw_precip` HDF table
  (8 km/30 min, 0.25 deg hourly, 0.25 deg daily), `rw_precip fetch` from the public
  `noaa-cdr-precip-cmorph-pds` bucket into a cache with SHA-256 receipts, per-period decode and
  accumulation into `gpuwm-obs.obs-grid.v1` packs, a `PrecipitationSource` for scoring and a remap to a
  model grid. The HDF decoder gains closed time bounds (`time_bounds_last_included_tick_seconds`) and
  `mm/day` rates; IMERG and CPC rows decode unchanged. `rw_precip` gains `--version`, and its `--abi`
  line grows accordingly. Tests: synthetic files in the CDR layout, and a live smoke
  (`WOOF_NETWORK_TESTS=1`) that matches netCDF4 exactly.
- MTG FCI water-vapour radiances in 3D-Var (opt-in coefficients). `python -m woof.rtm.crtm_build --add-fci`
  streams CRTM v3's `fix_REL-3.2.0.0.tgz` once and keeps `fci_mtg-i1`'s SpcCoeff and ODPS TauCoeff netCDF
  (IR channels 9-16). It checks them against pinned SHA-256s and converts them to CRTM v2.4.1's little-endian
  binary layout (`woof.rtm.crtm_coeffs`). Converting v3's `seviri_m11` netCDF this way reproduces the 2.4.1
  binaries byte for byte. Nothing from the package is redistributed: it carries no licence file. The FCI
  reader now names `fci_mtg-i1` (`fci_mtg-i2` for Meteosat-13, which has no coefficients yet).
  `woof.da.var.radiance.SATINFO["fci"]` is woof's own row, since WRFDA has no FCI `radiance_info`: SEVIRI's
  errors by counterpart channel, channels 10/11 (6.3/7.3 um) used, 10.5 um the window. VarBC knows FCI by
  RTTOV ids (32, 1, 61). The WRFDA-parity lanes are unchanged.
- Lightning flash-to-stroke scale, fitted from public data (queue #38). `python -m woof.obs.lightning_calibration
  fit-glm` streams every GOES GLM L2 LCFA file of a UTC day from NODD. It counts good flashes per 0.1 deg tile
  and fits them against NCEI's public daily NLDN tile counts, pooled over 1 deg block-days. On four public
  days in June and July 2026 (GOES-19, 105-75W 25-45N) the scale is 0.276 NLDN strikes per GLM flash (per day
  0.236-0.310). It is recorded per product in `STROKE_SCALES`. MTG LI is refused by name: there are no public
  ground counts in its view. The GSI lightning opt-in takes it with `--scale-from glm`; `--scale` stays 1 by
  default, and receipts carry `scale_basis`. The WRFDA lightning lane is unchanged. The
  GSI windows tool gives `grid_flashes` an explicit unit (it reads counts only), so a product-less CSV table
  works again after the per-product flash rate unit.
- Fire diurnal cycle from geostationary hourly FRP (opt-in, `fire_diurnal_profile = "geo_frp"`;
  default `"solar"` unchanged). Under the default `trailing_24h_dcycle` timing, each fire's daily
  total (GBBEPx's daily mean) is spread over the hours by the fire radiative power GOES-East/West
  ABI FDC saw over the same 24 h (NOAA's public bucket; the `bkr/geo` mirror holds no FDC), and the
  same shape scales the plume's hourly FRP (`woof/chem_geo_frp.py`,
  `woof/data/chem/fire/geo_frp_sources.json`). Fires are grouped on a 0.25 deg grid; where disks
  overlap the smaller view zenith wins, never a sum; a fire keeps the solar curve beyond 65 deg view
  zenith, with under 6 detections in 3 hours, or with more than 3 hours unscanned, and
  `FIRE_DCYCLE` records the profile each fire used. MTG FCI (LSA SAF FRP-PIXEL), Himawari (JAXA
  WLF) and GK-2A (NMSC) need accounts: read only from user-downloaded files under the fire-source
  cache, refused by name when absent, readers unverified against real files.
- Carries upstream WOOF 1.2.4 (1.2.3 and 1.2.4 merged on 1.2.2; gpuwm 3.0.14,
  gpuwm-hex 0.7.6, recast-woof-data 1.2.4). Upstream's new defaults are taken as
  shipped (user decision 2026-12-10): WOOF-ArWen's fast numerics defaults are on at
  every door (`WOOF_FAST_DEFAULTS=0` restores the 1.2.2 path), and hex `gfs_v17`
  runs the binary32 state (`GPUWM_HEX_GFS_V17_FAST_DEFAULT=0` restores binary64).
  Strict and exact numerics are unchanged and stay word-exact. WOOF-RDA
  (`recast-woof-rda`, the `woof rda` door, CUDA only) comes in unchanged next to the
  fork's data assimilation. The fork keeps its 256-level WSM6 workspace and
  Shinhong bound, and takes upstream's per-depth compile tiers (no fixed ceiling) for
  KF, MSKF and YSU. Upstream's fast-libm WSM6 diff is rebased onto the fork's
  `wsm6.cu`. Where the fork and upstream fixed the same thing, upstream's code is
  used. Upstream's fused fast slow-forcing kernel stands down on specified
  boundaries in correct mode (FQ17): it has no x fourth-order arm at the third
  column from a forced edge, so the ordinary kernels run there. Merge fixes where
  upstream's new code met fork signatures: the fast acoustic mass kernel and the
  rk3 graph carry the fork's `mu_relax` pair; fast scalar advection and fast PD
  renormalisation honour `zero_first`; `wrf_diff_opt1_horizontal_set` carries
  `v_mass`; the rk3 CUDA graph (`WOOF_RK3_GRAPH=1`) routes the fork's batched
  launches (diff6, LBC relaxation and finalize tables, moist species batch) through
  its dt-pointer launches so a replay at a new step is not frozen at the captured
  one; the mp28 Thompson-aerosol graph is keyed by dt when the fork's closure or
  lamc tier runs; strict health stops on the failing step again.
- Per-level interval-mean wind: `[output] level_wind_mean = true` (tree-wide or per domain) folds every
  completed step into `U_LEVMEAN`, `V_LEVMEAN` (destaggered, grid-relative), `W_LEVMEAN` (mass levels) and
  `WSPD_LEVMEAN` (mean of the speed) on `Time, bottom_top, south_north, west_east`, plus
  `LEVMEAN_WINDOW_S`. Time-weighted float32 running mean in the dycore epilogue, reset after each history
  write, restarted on resume (the hub-height window's rules). One inline kernel (`--fmad=false`), word-exact
  against its NumPy mirror on CUDA, on Metal through the facade. Kept by `full`, `severe` and `energy`;
  refused with `minimal`, `windfarm`, `balloon`, a between-hours subset that drops it, streamed domains,
  member capture and relocation. Named in the Icechunk names table (`woof/core/level_wind_diag.py`).
- New correction `diff_6th_rate_per_second` (correct-mode FQ20, default on; off in exact mode). WRF's
  sixth-order filter removes the fraction `diff_6th_factor` of the 2dx mode every step, so its damping per
  second goes as 1/dt and the solution does not converge as the step shrinks. This was the root cause of the
  urban LES dt bias: at 10 m, dt 0.15 s against 0.075 s gave +128% near-ground w variance, and matching the
  filter's rate per second brought every statistic back inside the seed noise (docs/dev/URBAN-LES-SPEED.md
  "dt bias: root cause"). The factor is now WRF's at WRF's step guideline (6 s per km) and is composed over
  the run's dt. A run at the guideline step is unchanged. Every other correct-mode diff6 run changes: a
  mesoscale run at 5 s per km with factor 0.12 now filters 0.101 per step. WRF-semantics diff6 gates and the fork-form oracle
  pin the per-step factor (`tests/test_diff6_rate_per_second.py`).
- GFS v17 adjoint report tools read the finite-difference size "closest to 1" through
  `woof.ad.gfs_v17.check.credible_central`, as the gates beside `slot_gates` already do (FU-12): the
  carried-field summary of `tools/ad_gfs_v17/check_radiation_chain.py`, and the `best |r-1|` report fields
  of `tools/ad_tempo_gfs/{gate,phase2_gate,radii_gate}.py` and
  `components/hex/tools/ad/gfs_v17_phase2_{check,switch_check}.py` through the new
  `credible_functional` (one functional J, read with J's own rounding floor; a binary32 forward resolves a
  size at the door's 1e-2 bar; the TEMPO gate leaves out sizes whose steps cross a switch). A tangent
  error that the h^2 truncation cancels at one size is no longer reported as clean there. A pair with no
  size to read now reports `None` (unknown), not a number. Verdicts still come from `taylor_test`.
  `tools/ad_tempo_gfs/fd_noise.py` is a rounding-floor study, not a gate, and is unchanged.
- Lightning flash rate unit per product. The gridded flash rate's unit (flashes per area per interval) is no
  longer one global default: `woof.obs.lightning.FLASH_RATE_UNITS` gives it per product (`mtg-li-lfl` and
  `glm`: Fierro et al. 2012, 9 km2 per 600 s; `wrfda`: WRFDA's 81 km2 per 1800 s), `read_li_lfl` names its
  product, a CSV table is named with `--product` / `--flash-product` (or given `--reference-area-km2` and
  `--reference-seconds`, which override), and a table with no product, an unknown product, one of the two
  reference values alone, or flashes of different products is refused by name. `woof var-lightning-obs`
  (the WRFDA lane) defaults to the flashes' product unit (9 km2 / 600 s for LI and GLM, so no change for them;
  `--unit-product wrfda` selects WRFDA's 81 km2 / 1800 s). A CSV table now needs `--flash-product` or an
  explicit unit there, where it used to get 9 / 600 silently. The
  lightning grid file records the unit's basis. WRFDA parity gates pass the unit explicitly and are unchanged.
- Partial-depth nest as an urban LES leaf (URBAN-LES-SPEED lever 2). A `partial_nest` band now carries the LES
  closures km_opt 2 (TKE) and 3 (3-D Smagorinsky) with `diff_opt = 2` and no PBL scheme. Their vertical fluxes
  close on the interface as on a model top, and TKE stays the band's own, as WRF nests leave it. Resolved
  buildings (`obstacle_opt`) run on the band from its truncated levels; one that reaches the top zone is
  refused by name. The terrain-following-interface refusal names the etac needed.
  `woof.verify.partial_nest_envelope.build_urban_les` is a synthetic 40 m to 10 m urban band (no site data),
  and `tests/test_partial_nest_les.py` runs it. Bands still write no checkpoints.
- VarBC channel layout. Two scenes of one sensor with different bands (`from_imager_scene` drops a band a scene
  lacks) made the shared VarBC step abort the whole FGAT or 4D-Var run ("batches with different channels").
  `radiance.common_channel_layout` (used by `radiance_term` and `radiance_term_slots`) now widens a sensor's
  records, over all slots, to the sorted union of their channels when they differ: the channel a record lacks
  is NaN there and QC rejects it as missing (reader `qc` -1, `error` NaN). Records that already agree are
  returned unchanged (the CLI builds a cold-start VarBC template from the union), so the exact-mode path and the WRFDA gates do not move.
- 4D-Var with radiances and outer loops (`max_ext_its > 1`; plan 4D.6.R-c): no longer refused. VarBC is
  updated after every loop from that loop's `xhat` (`da_varbc_update`), preconditioned in loop 1 only, and
  pixels that are not monotonic in a loop stay missing later, as in WRFDA. On the two-loop L1 lane with
  the SEVIRI-like scene and VarBC, each loop's `J0` and final `J` agree with WRFDA 4.8.1 and 4.7.1 to
  1.3e-3, the log lines match, increments correlate at >= 0.9994, and `VARBC.out_01` / `VARBC.out`
  agree within 1e-3. `tools/wrfda_oracle/apply_dump_patch.sh` also dumps loops 2 and 3.
- MPAS-Ocean Holland-Jenkins land-ice fluxes (plan item C5). `config_land_ice_flux_formulation =
  'HollandJenkins'` and `config_land_ice_flux_useHollandJenkinsAdvDiff` now run
  (`woof/hex/mpas_ocean/land_ice_v842.py`, `.cu`): the HollandJenkins transfer velocities of
  `ocn_compute_land_ice_flux_input_fields` (the turbulent term's `log` from the MIT-licensed transcriptions
  of glibc's `logf`/`log`; the molecular terms gfortran folds at compile time, as words) and
  `compute_HJ99_melt_fluxes` with its freeze solution. Word-exact at RKIND 4 and 8 on CUDA, Metal and host
  against v8.4.2 compiled verbatim (`tests/test_mpas_ocean_land_ice_parity.py`, three new cases in
  `mpas_ocean_land_ice` and two in `mpas_ocean_land_ice_diagnostics`, which gains the mesh's `fCell`; the
  earlier cases regenerate byte for byte). Two v8.4.2 quirks are kept in exact mode and corrected by default:
  `woof_land_ice_hj_transfer_velocity` (v8.4.2 leaves the friction velocity out of the transfer velocity,
  `1/(Gamma_turb + Gamma_mole)`) and `woof_land_ice_hj99_advdiff` (v8.4.2 cannot run the advection-diffusion
  fluxes: it looks up three freeze scratch fields under names its Registry does not declare; exact mode
  refuses the option by name, the oracle's stream supplies the fields under the names the code reads). A
  non-positive interface salinity stops the run as v8.4.2's `MPAS_LOG_CRIT` does. The two options are G in
  the registry inventories.
- MPAS-Ocean tensor horizontal momentum mixing (plan item C4). `ocn_vel_hmix_tend`
  (`woof/hex/mpas_ocean/pgrad_hmix_v842.py`, `.cu`) now runs `config_use_mom_del2_tensor` and
  `config_use_mom_del4_tensor`: the strain rate (`mpas_strain_rate_R3Cell`), its cell-to-edge average, the
  divergence of the tensor (`mpas_divergence_of_tensor_R3Cell`) and the R3-to-normal-vector projection of
  `mpas_tensor_operations`, `mpas_matrix_operations` and `mpas_vector_operations`, one thread per cell or
  edge and level, no atomics. Word-exact at RKIND 4 and 8 on CUDA, Metal and host against v8.4.2 compiled
  verbatim (`tests/test_mpas_ocean_pgrad_hmix_parity.py`, five new cases in `mpas_ocean_pgrad_hmix`,
  including boundary edges; `woof hex ocean verify`). One v8.4.2 quirk is kept in exact mode and
  corrected by default: `woof_del4_tensor_viscosity` (v8.4.2 adds the del4 tensor coefficient, m^4/s,
  into the diagnostic viscosity at every level). The tensor refusals are removed and the four options
  are G in the registry inventory. The integrators refuse a tensor form by name when the mesh pool lacks
  `edgeNormalVectors`/`edgeTangentVectors` (v8.4.2's `mpas_initialize_vectors` is not ported). The oracle build cuts the operators' hmix routines verbatim out of
  `src/operators/` in place of their stand-ins; every existing MPAS-Ocean fixture regenerates byte for byte.
- 4D-Var with radiances and `jcdfi_use` (plan 4D.6.R-b): no longer refused. On WRFDA 4.8.1's and 4.7.1's
  L1 lane with the SEVIRI-like scene, VarBC and `jcdfi_use`, `J0` agrees to 2e-4, the final `J` to 9e-4,
  `Jc` to 5e-3, the 36 log lines match, increments correlate at >= 0.9995 and `VARBC.out` within 1e-3.
- MPAS-Ocean tracer packages, ohlmann00 short wave, tanh vertical mixing and debug tracers (plan item C3).
  `ocn_tend_tracer` (`woof/hex/mpas_ocean/tend_tracer_v842.py`, `.cu`) now runs the surface restoring
  (the active tracers' monthly salinity restoring at `config_salinity_restoring_constant_piston_velocity`,
  on the clipped deltaS the caller supplies), the interior restoring, the exponential decay, the ideal-age
  and TTD forcing for the active and debug tracer groups, and `config_sw_absorption_type = 'ohlmann00'`
  (Ohlmann and Siegel coefficients, the cloud ratio from swForcing's clear-sky radiation). `ocn_vmix_implicit`
  (`vmix_v842.py`, `.cu`) adds the tanh viscosity and diffusivity (`config_use_tanh_visc`/`_diff`; the
  correctly rounded CORE-MATH `tanhf`/`tanh`) and mixes the debug tracers, each group with its own KPP
  non-local surface flux. Word-exact at RKIND 4 and 8 on CUDA, Metal and host against v8.4.2 compiled
  verbatim (`tests/test_mpas_ocean_tracer_forcing_parity.py`, `tests/test_mpas_ocean_vmix_tanh_parity.py`,
  fixtures `mpas_ocean_tend_tracer_forcing`, `mpas_ocean_vmix_tanh`). Two v8.4.2 quirks are kept in exact
  mode and corrected by default: `woof_exponential_decay` (v8.4.2 multiplies by `exp(-rate)`) and
  `woof_ideal_age_mask` (v8.4.2 masks every level). The refusals for these options are removed. The
  integrators still refuse `config_use_debugTracers`. The monthly forcing readers are the caller's.
  The oracle build compiles the five tracer-group modules and the variable short-wave module (cut)
  verbatim in place of their stand-ins; the existing fixtures are unchanged.
- MPAS-Ocean init mode, second part (plan item P1b). `woof/hex/mpas_ocean/init_v842.py` now also
  runs `config_init_configuration` 'internal_waves' (z-level and isopycnal), 'sea_mount' (sigma and
  z-level; linear and exponential stratification), 'soma' (spherical: bathymetry, the T/S profile
  on `config_eos_linear_alpha`, the surface restoring, the wind stress, 2 omega sin(lat)) and
  'ziso' (flat or sloping bathymetry, both wind stress forms, both restoring sponges, the frazil
  test, `config_write_cull_cell_mask`). Word-exact at RKIND 4 and 8 on CUDA, Metal and host against
  the four modules compiled verbatim (`run_init.F90`, `tests/test_mpas_ocean_init_parity.py`); at
  RKIND 8 internal_waves', soma's and ziso's binary64 `sin`/`cos` are glibc's under the LGPL opt-in
  in exact mode and correctly rounded in correct mode. Refused by name: the planar cases on a sphere
  and soma on a plane, a layer or stratification type v8.4.2 leaves unset, `config_soma_vert_levels`
  / `config_ziso_vert_levels` other than nVertLevels (v8.4.2 overwrites the dimension), the
  1dCVTgenerator grid for the cases (they pass no config pool), ziso's debug tracers without the
  group. A soma or ziso column shallower than the first level keeps its depth (v8.4.2 reads
  `refBottomDepth(0)`). The rx1 constraint and the Haney number are plan P1c. The init oracle gains
  an empty `mpas_stream_manager` (`stubs_stream.F90`, not linked into the E3SM oracle); the init fixture is regenerated (the cases carry the new fields).
- MPAS-Ocean init mode, first part (plan item P1a). `woof/hex/mpas_ocean/init_v842.py` (`init_v842.cu`)
  runs `ocn_init_mode_run`'s case setup for `config_init_configuration` 'baroclinic_channel',
  'lock_exchange' and 'overflow' (every layer type and direction), and the shared machinery:
  `ocn_generate_vertical_grid` (uniform, 60layerPHC, 42layerWOCE, 100layerACMEv1,
  1dCVTgenerator), `ocn_alter_bottomDepth_for_pbcs` (`config_alter_ICs_for_pbcs`, partial and full
  cells), `ocn_compute_layerThickness_zMid_from_bottomDepth`, the cell markers, the forward mode's
  maximum mesh density and `ocn_init_routines_compute_mesh_scaling`. Word-exact at RKIND 4 and 8 on
  CUDA, Metal and host against the v8.4.2 init mode compiled verbatim
  (`tools/mpas_ocean_oracle/run_init.F90`, `tests/test_mpas_ocean_init_parity.py`, `woof hex ocean
  verify`). At RKIND 8 baroclinic_channel's binary64 `sin` is glibc's under the LGPL opt-in in exact
  mode (refused by name without it) and correctly rounded in correct mode. The global extents are
  host minima/maxima, no atomics. Other init configurations are refused by name (P1b: rx1/Haney,
  internal_waves, sea_mount, soma, ziso); the forward step still refuses
  `config_hmix_scaleWithMesh`. The oracle stubs gain integer fields and `mpas_dmpar_max_real`;
  the existing fixtures are unchanged.
- Radiances with the FGAT hybrid and 4DEnVar (plan 4D.6.R-a). `--fgat-radiance-scene` / `radiances=` now
  run with an ensemble. In 4DEnVar each slot's pixels go through that slot's increment (static plus that
  slot's ensemble part; `da_transform_vtoy.inc` 166-221); in the FGAT hybrid every slot's go through the
  one increment. VarBC's block follows the alpha control variables. Against WRFDA 4.8.1 and 4.7.1
  (`tests/test_var_4denvar_radiance_wrfda.py`, `run_4denvar.sh` with `SEVIRI=dir`), both schemes use
  WRFDA's radiance values; `J0` agrees to 5e-16, all 51 log lines to at most 2.8e-13 and the final `J`
  to at most 3.1e-14. The increments correlate at 0.9999999996 or better, and `VARBC.out` agrees to its
  3 decimals.
- MPAS-Ocean frequency-filtered thickness, z-tilde (plan item C2). `config_use_freq_filtered_thickness`
  runs on the split-explicit (and unsplit) and RK4 integrators (`woof/hex/mpas_ocean/freq_filtered_thickness_v842.py`,
  `.cu`): `ocn_tend_freq_filtered_thickness` (`config_thickness_filter_timescale`,
  `config_use_highFreqThick_restore` / `_restore_time`), `ocn_high_freq_thickness_hmix_del2_tend`
  (`config_use_highFreqThick_del2`), the ALE thickness adding the new high-frequency thickness, and
  the `highFreqThickness` / `lowFreqDivergence` updates where v8.4.2 makes them (the split step's
  stage 1, half steps and final step; RK4's provisional state, substeps and accumulation); the
  forward mode shifts both fields' time levels. Word-exact over N forward steps at RKIND 4 and 8 on
  CUDA, Metal and host against v8.4.2 compiled verbatim (`tests/test_mpas_ocean_ztilde_parity.py`,
  fixtures `mpas_ocean_forward{,_rk4}_ztilde`). The refusal by name on both integrators is removed.
  The oracle build compiles `mpas_ocn_high_freq_thickness_hmix_del2.F` verbatim in place of its
  stand-in; the existing fixtures are unchanged.
- WSM3 / Eta Ferrier cold cloud in the legacy radiation (the 4D-Var L0 J0 gap,
  docs/dev/WRFDA-4DVAR-PLAN.md "4D.6.J0gap"). Dudhia's shortwave (`ra_sw_physics = 1`) and
  RRTM's longwave (`ra_lw_physics = 1`) now re-phase cloud and rain below 273.15 K as ice and
  snow for a scheme without cloud ice, as WRF's SWRAD and RRTMLWRAD do; woof had radiated
  them as liquid. New correction `rrtm_lw_cold_cloud_ice` (correct-mode FQ19, default on):
  WRF's RRTMLWRAD then overwrites that ice with the zero dummy `QI3D` and drops the cold
  cloud; exact mode does the same. A strict WRF process (`GPUWM_WRF_EXACT=1`) now also
  defaults `seaice_prognostic` off, as WRF has no such model. The L0 lane's woof J0 moves from
  4.5e-3 to 3.9e-4 of WRFDA 4.8.1's on CUDA (6e-5 on the host).
- MPAS-Ocean RK4 integrator (plan item C1). `config_time_integrator = 'RK4'` runs
  `ocn_time_integrator_rk4` (`woof/hex/mpas_ocean/rk4_v842.py`, `rk4_v842.cu`) in the forward mode:
  the provisional state, four stages with the substep diagnostics (GM's bolus velocity in the
  transport velocity), the accumulated update, the tracers' cleanup, implicit vertical mixing, and
  `config_filter_btr_mode`'s removal of the tendency's vertical mean. Word-exact over N forward
  steps at RKIND 4 and 8 on CUDA, Metal and host against `mpas_ocn_time_integration_rk4.F`
  compiled verbatim (`tests/test_mpas_ocean_forward_rk4_parity.py`; plain, GM and Redi, and
  CVMix/KPP at RKIND 8). v8.4.2's two quirks are kept: the substep diagnostics read the old state's
  tracers except in the equation of state, and the provisional `ssh` is a stale copy.
  `config_use_freq_filtered_thickness` (z-tilde) is still refused by name. The oracle build
  (`tools/mpas_ocean_oracle`) gains `mpas_pool_clone_pool` and the pool calls RK4 makes, and
  `ocn_filter_btr_mode_tend_vel` in the diagnostics cut; the existing fixtures are unchanged.
- MPAS-Ocean host-backend lane (P0b). `WOOF_BACKEND=host pytest tests/test_mpas_ocean_*parity.py
  tests/test_mpas_seaice_timestep_parity.py` runs every ocean and sea-ice piece-parity gate on the
  host C++ backend, word-identical to the v8.4.2 fixtures (`tests/conftest.py` installs the
  host facade first; on a host whose zarr imports CuPy at plugin load, add `-p no:zarr`). The 32-lane column layout is refused by name on host, which runs one lane per
  edge. `tests/test_mpas_ocean_reduction_audit.py` pins the fixed-order reduction audit: no atomics,
  shared memory or reduction trees in the ocean kernels, only serial level-order sums.
- MPAS-JEDI 4.0.1 CPU oracle (`tools/mpasjedi_oracle`): all 61 `mpasjedi_*` ctests pass (was 39). Two documented
  source patches (`patches/`, applied by `build.sh`): BUMP registry no longer runs the fckit finalizer at teardown,
  and ESMF is initialised once per process.
- MPAS-Ocean inventory and pin manifest (plan item P0). `woof hex ocean
  options` reads a status column (G/U/P/M/E) from the v8.4.2 inventory (248
  options: 170 G, 2 U, 11 P, 65 M) and, with `--lane e3sm`, the new E3SM
  v3.2.0 inventory (389 options: 214 E3SM-only; the plan's 388 missed
  `configure_cvmix_kpp_minimum_OBL_under_sea_ice`). `woof hex ocean status`
  reports the counts. `data/source-diff-v842-e3sm.json` lists every source
  file and routine of the two trees as identical, comments-only, different or
  one-sided (`tools/mpas_ocean_source_diff.py`), so the lanes can share
  kernels. Correct mode refuses `config_use_cvmix_tidal_mixing` and
  `config_use_cvmix_double_diffusion` by name (v8.4.2 only initialises them);
  exact mode keeps the no-op. Also refused by name: the high-frequency
  thickness options, `config_dzdk_positive`, `config_hmix_scaleWithMesh`, and
  non-default `config_cvmix_prandtl_number` / `config_cvmix_kpp_stop_OBL_search`.
  `components/hex/examples/coupled-ocean-ian-2022.json`, the coupled-ocean
  case file the work notes refer to, is restored (it was never in the tree).
- 4D-Var and FGAT re-pin to WRFDA 4.8.1 + WRFPLUS 4.8.1.
  - `tools/wrfda_oracle/build_4dvar.sh` builds both from a manifest-checked
    recursive clone of tag v4.8.1. The release tarball lacks the physics
    submodules that WRFPLUS needs.
  - `VER=4.7.1` keeps the old oracle. `run_4dvar.sh` takes `NL_SET` to add
    namelist options, and `run_fgat.sh` runs a serial `wrf.exe`.
  - The L1, L0 and FGAT gates take `WOOF_WRFDA481_*` run directories.
    `WOOF_VAR4D_GENERATION` defaults to `wrf_481`.
  - Diff: WRFDA's `var/` has no code change from 4.7.1. WRFPLUS's TL/AD are
    unchanged, so there was nothing to port (docs/dev/WRFDA-4DVAR-PLAN.md
    4D.6.A0).
- `woof.hex.var` observations (experimental, Python API; hex plan item H2a):
  OOPS's barycentric interpolation, MPAS-JEDI's GeoVaLs, an IODA reader and
  UFO's `VertInterp`, `GnssroRefNCEP`, `SfcCorrected` (UKMO) and `Identity`
  with tangent linears and adjoints, as the solver's `ObsTerm`
  (`woof.hex.var.obs.HexObsTerm`). Against MPAS-JEDI's `hofx3d` on x1.2562
  (`tools/mpasjedi_oracle/dump_h2a.sh`, six obs spaces): H(x), GeoVaLs and
  stencils word for word on glibc x86-64 in exact mode, H(x) within 1.9e-15
  of each obs space's RMS on macOS; dot tests to 1e-15. Exact mode keeps
  UFO's binary32 `SfcCorrected` and refuses UFO's out-of-bounds linear
  `VertInterp` scaling, which correct mode (the default) fixes.
- `woof.hex.var` (experimental, Python API; hex 3D-Var/4D-Var plan item H1):
  MPAS-JEDI 4.0.1's mesh geometry (with MPAS's start-up edge normals and
  reconstruction coefficients), psi/chi to winds, `Control2Analysis` and the
  `add_incr` analysis-to-model change, as tangent linear and adjoint, plus
  the analysis file and the bundle's `increment.nc`. Against MPAS-JEDI on
  x1.2562 (`tools/mpasjedi_oracle/dump_h1.sh`): K K^T Dirac responses to
  2.6e-15 and the analysis after one 3D-Var outer loop to 1.6e-14 of the
  increment; dot tests to 1e-14. Corrections are on by default (a zero
  increment gives a byte-identical analysis); `mode="exact"` keeps
  MPAS-JEDI's humidity round trip, hydrometeor clipping and dummy inverse.
- `woof var` runs WRFDA's multi-incremental 4D-Var (`--multi-inc 1|2`,
  `--omb-dir`; Python `analyse(multi_inc=..., omb_dir=...)` and
  `woof.da.var.multi_inc`): stage 1 writes each slot's full-resolution
  innovations as WRFDA's `gts_omb` files, stage 2 minimises on a thinned grid
  with them, and `thin`/`bdy`/`bilin` (word for word against `da_thin`,
  `da_bdy`, `da_bilin`) make the low-resolution inputs and carry the
  increment back. Against WRFDA 4.7.1 on the cropped tutorial (88x58 thinned
  to 30x20, lane L1): stage 1's files hold the same reports with slot 1's O-B
  to 5e-12; stage 2's J0 is within 5.2e-4, the final J within 6.6e-4, 26
  iterations against 27; increments correlate to >= 0.99928 on both grids
  (against 4.8.1: J0 5.4e-4, final J 7.1e-4, the mass fields' increments
  0.9972, an open gap).
  Each inner iteration is 5.5 times cheaper on a 99x99x256 synthetic grid
  thinned by 3. WRFDA's id-matching and `da_bilin` missing-variable quirks
  are corrected by default (exact mode keeps them). `max_ext_its > 1`,
  radiances, lightning, `var4d_lbc` and the hybrid stay refused with it.

- `woof var --4denvar` takes WRFDA lightning (`--fgat-lightning-obs`, one
  file per slot): each slot's lightning sees that slot's increment, as in
  WRFDA's 4DEnVar. Against a lightning-patched WRFDA 4.8.1 4DEnVar run, all
  51 minimiser lines of the reference tier agree to 1.2e-13, and the oracle
  tier gives the reference's words on CUDA and Metal; the production tier's
  final J is within 7.3e-9 of WRFDA's.
- Radar latent-heat nudging (`lhn_apply`) runs on Metal: it counted its
  increments with a 64-bit `atomicAdd`, which Metal lacks, and now counts
  each step in 32 bits. Lightning DA is checked on the device tiers (the
  oracle tier is the reference's words on CUDA and Metal).
- `woof var --4denvar` runs on the device tiers: `--tier oracle` (binary64 on
  CUDA and on Metal's soft binary64) gives the reference tier's words, and
  `--tier production` (binary32) meets the production tolerances against
  WRFDA 4.8.1's 4DEnVar. docs/var.md lists what is still refused on Metal
  or with 4DEnVar, and why.
- Host backend (`WOOF_BACKEND=host`): an `ElementwiseKernel` output that is
  a strided view now starts from the view's values, as in CuPy, where output
  parameters are read-write. The facade staged it through an uninitialised
  buffer, so `microphysics_zero_out`'s floor on each field's boundary ring
  wrote garbage into the moisture fields, and a full-physics forecast went
  non-finite at step 2 on the host while CUDA ran it cleanly
  (`tests/test_hostfacade_elementwise_inout.py`).

- `woof var` runs WRFDA's ensemble schemes over the FGAT window (reference
  tier): the FGAT hybrid (one ensemble for every slot) and 4DEnVar
  (`--4denvar`, WRFDA `use_4denvar`; one ensemble per slot from
  `--fgat-ep-dir` or the members' records at each slot's time; Python
  `woof.da.var.envar4d`). Against WRFDA 4.8.1 on the 7-slot FGAT case with
  ten members per slot, 4DEnVar follows all 50 iterations to 1.9e-13 and
  WRFDA's control vector (alpha fields included) to 1.6e-13; the increments
  meet O7, as do the FGAT hybrid's (`tests/test_var_4denvar_oracle.py`).
  WRFDA 4.8.1's own 4DEnVar aborts in `da_solve`'s deallocations after the
  last outer loop; the oracle script works around it. Hybrid 4D-Var
  (`var4d` with an ensemble) stays refused.

- `woof var` assimilates lightning as WRFDA 4.8.1's `use_lightningobs` does
  (experimental, `woof.da.var.lightning_wrfda`): `--lightning-obs ob.lightning`
  for 3D-Var, `--fgat-lightning-obs` per slot for FGAT and `--4dvar`, with
  `--lightning-use`, `--min-flashrate` and `--lightning-min-rh`. Flash rates
  become `w`, divergence and saturated-`qv` pseudo-observations with WRFDA's
  QC, `Jo` and `H'`; in 4D-Var `w` sees the TL model's `w`.
  `woof var-lightning-obs` writes WRFDA's lightning file(s) from MTG LI
  flashes or a flash CSV, binned by slot. Against compiled WRFDA 4.8.1 on a
  synthetic case (3D-Var, lightning only, and FGAT on a patched oracle,
  `tools/wrfda_oracle/apply_lightning_patch.sh`, because WRFDA 4.8.1 cannot
  read lightning per slot): `J0` and the final `J` to 5e-16, every qc flag,
  and the increments to the 3D-Var gate's tolerances (docs/var.md, "Lightning").

- `woof var --4dvar` runs WRFDA's 4D-Var from the command line: with
  `--boundary wrfbdy_d01 --namelist namelist.input` and one observation file
  per slot, woof's own forecast of the window (the namelist's full physics,
  WRFDA's `da_nl_model`) gives the trajectory and every slot's first guess,
  P3a's binary64 window with WRFPLUS physics is the TL/AD (`--tl window`,
  the default; `--tl identity` stays), and `--max-ext-its N` reruns the
  forecast from each loop's analysis with the boundary increments. New
  flags `--trajectory forecast|fgat`, `--nl-model forecast|window` (the
  window's own run, for WRFDA's adiabatic lane), `--scheme`, `--work`,
  `--wrfvar-output`; `--ntmax` takes one count per loop; each loop's `J` is
  in `notes.var.var4d.outer_loops`. Host or CUDA; Metal is refused.
- 4D-Var supports WRFDA's `var4d_lbc = .true.` (`Var4D(lbc=True,
  lbc_first_guess=fg02)`, `woof var --4dvar --var4d-lbc`). It was refused
  by name before.
  - The boundary at the window's end joins the control vector with its own
    `Jl` term.
  - The end perturbation drives the tendency tables in the TL and the
    adjoint, and enters each outer loop's table update.
  - The end-of-window analysis (`ana02`) and the updated `wrfbdy_d01`
    (WRFDA's `da_update_bc` with `var4d_lbc`) are written for the forecast
    that follows.
  - Checked against compiled WRFDA 4.7.1 and 4.8.1 on the L1 lane, one and two
    loops (docs/var.md). WRFDA itself writes `ana02` as a copy of `fg02`; that is
    `--var4d-lbc-end wrfda`, and the default adds the end increment. The
    forecast path is unchanged.

- 4D-Var: WRFDA's weak digital-filter constraint `Jc` (`jcdfi_use`,
  `jcdfi_diag`, `jcdfi_penalty`, with `dfi_nfilter` 0-7 and
  `dfi_cutoff_seconds`): the window's TL accumulates the DFI-weighted state
  over every step, `Jc` joins `J` and the CG's Hessian-vector products
  through the AD, and the log gains `Final value of Jc`
  (`Var4D(jcdfi=JcDFI(...))`, `woof var --4dvar --jcdfi-use`). The
  `--jcdfi-use` refusal is gone; `dfi_nfilter 8` stays refused.

- The 4D-Var window (`Window(physics="wrfplus")`) linearises about a
  convective forecast, as WRFDA 4.8.1 and WRFPLUS 4.8.1 do. It covers an
  ice scheme's moist species (Thompson's qi, qs and qg), a PBL scheme with
  no cumulus, `diff_opt 2` / `km_opt 4` on a moist state, and
  `zadvect_implicit`, which WRFPLUS's TL runs without IEVA.
  `diff_6th_opt 1` and `2` (with `diff_6th_slopeopt`) are ported, with or
  without physics. They match WRF 4.8.1's `sixth_order_diffusion` and
  WRFPLUS 4.8.1's TL/AD to 1e-13. The host backend's `cp.broadcast_to` is
  now writeable, as CuPy's is, so a real case's physics initialises on the
  host. Gate: `tests/test_var_window_fullphys.py` (docs/var.md).
  The CLI's L1 and L0 gates run per oracle lane (4.8.1 at `wrf_481`, 4.7.1
  at `wrf_471`). They had indexed #1116's per-oracle tolerances by loop.
  L0 at `max_ext_its 2` is gated through loop 2 against both oracles. The
  L0 final-J "drift" was `wrf_481` measured against 4.7.1: at `wrf_471`
  it is 5.0e-4.

- FGAT and 4D-Var take radiances per time slot (`woof var
  --fgat-radiance-scene`, `analyse(radiances=...)` with `fgat=`): WRFDA's
  binning by `time_slots`, per-slot screens, thinning, first guess and
  K-matrix, one VarBC over the window, and `H' M'` per slot in
  `FourDObsTerm`. Found by the gate, and fixed for 3D-Var too: humidity
  above 75 hPa set to 0.001 g/kg, the sea skin temperature from `SST` (else
  `TMN`, WRFDA's `xb%tgrn`), and `SEAICE` read as `XICE`. `VarBCSettings(jp_form="wrfda_exact")`
  keeps WRFDA's `grad_jp` and `da_varbc_update`. Gated against WRFDA 4.8.1
  and 4.7.1 FGAT and 4D-Var (L1) on a synthetic SEVIRI-like scene (docs/var.md).
- `woof var --increment PATH` also writes the analysis minus the first guess
  (the bundle's `increment.nc` form, float64) beside a bundle inserted at
  once, for a nested cycle that applies it to a checkpoint (a bundle carries
  `increment.nc` only with an IAU window), and refuses a path inside the
  bundle. A test shows that a step from an edited checkpoint re-diagnoses
  `p`/`al`/`alt` from the edited prognostics. A strict (`GPUWM_WRF_EXACT=1`)
  checkpoint, whose first step reuses the stored diagnostics, now records the
  analysed fields and its restore re-diagnoses them (and `muts` for `MU`).
  CONFIGURATION.md now says delayed activation runs on the native prepared
  tree too.

- Nested analysis cycles without driver workarounds:
  - History frames carry the vertical-coordinate and base-state words
    (`DNW`, `RDNW`, `DN`, `RDN`, `FNM`, `FNP`, `C1H`..`C4F`, `P00`, `T00`,
    `TLP`, `TISO`, `TLP_STRAT`, `P_STRAT`) on every route, not only for a
    domain read from a WRF file (whose own words still win). `woof var`
    can analyse a GRIB-prepared domain's history directly.
  - `woof var` takes compressed (NetCDF-4) history as its first guess and
    writes the bundle from a word-for-word CDF-5 copy.
  - A nest whose `start_time` is at or after the run's stop is dormant
    (checkpointed `NOT_STARTED`) instead of refused, so short restart legs
    keep one tree and a late nest starts in the leg that holds its start.
    A nest whose start is a run's stop is no longer opened at that stop
    (as in WRF): it is checkpointed `NOT_STARTED` and the next leg opens it
    from the restored, analysed parent. A restart of a not-yet-started nest
    no longer refuses its empty tslist record.
  - `[radar_heating]` on a tree leaves a dormant nest, and a delayed child
    of a one-way tree starting mid-leg, unheated and named under `unheated`
    in its receipt (refused only where feedback = 1 would overwrite a heated
    parent); a nest opened at a leg's first boundary is heated from its
    opening, and a dormant nest needs no windows.
- Lightning and IR cloud analysis for storm-resolving cycles
  (experimental, uncalibrated; docs/lightning-da.md):
  - `woof obs lightning` grids MTG LI flashes or a flash CSV.
  - `woof.da.lightning` adds Fierro (2012) moisture nudging and pseudo-RH
    soundings for `woof var`.
  - `woof.da.satellite_cloud` clears and builds cloud from an
    IR-window scene, with parallax correction.
  - `woof.da.tree_increments` writes WRF-named increments onto nested
    tree checkpoints.
  - GSI's lightning-to-reflectivity proxy (`convert_lghtn2ref` and
    `read_Lightning2cld`, NOAA-EMC/GSI f5be29ce, LGPL-3.0) as the explicit
    opt-in `gsi_lightning` (`WOOF_ENABLE_GSI_LIGHTNING=1`,
    `optional/gsi_lightning`, not in the wheels or the sdist). Bitwise
    against the unchanged Fortran (gfortran -O0 -ffp-contract=off, 10
    cases x 2 seasons). `optional/gsi_lightning/tools/lightning_ref_windows.py`
    writes `[radar_heating]` windows from LI flashes.
  - `[radar_heating]` on prepared trees: the tree runner heats every domain
    from `<windows>/dNN`. `woof sim --radar-heating-table` relays the table to
    either runner. New key `anchor = "restart"` makes a resumed leg its own
    forced period (windows end at restart + n x `window_minutes`), so each
    leg of a cycle is heated from its own windows. A window receipt with
    `cone_filled: true` skips the door's cone fill (GSI's order for a
    lightning-only field).
- CRTM setup is one command: `python -m woof.rtm.crtm_build --install`
  clones the pinned CC0 tag `v2.4.1-jedi.2`, builds `libwoof_crtm` (under
  `pixi exec` when there is no netCDF-Fortran, with its runtime libraries
  copied beside it), streams CRTM's coefficient package from SSEC keeping only
  the imager sensors' files, and writes a receipt, all into
  `$WOOF_CRTM_HOME` or `~/.woof/crtm`. `ClearSkyOperator` and
  `woof var --radiance-scene` find it with no environment variables;
  `WOOF_CRTM_LIB`/`WOOF_CRTM_COEFFS` still override. Not bundled in the
  wheel: it would need netCDF-Fortran and gfortran runtimes per platform, and
  the coefficient package carries no licence file.
- Carries upstream WOOF 1.2.2 (1.2.0, then 1.2.1 and 1.2.2 on top; gpuwm
  3.0.10, gpuwm-hex 0.7.3). The fork's schedule runner wraps its callbacks with upstream's
  opt-in step timer (`WOOF_STEP_TIMING`); YSU takes upstream's `out`
  buffers alongside the fork's `surface_heat_exner`; the hex subcycle
  graph's key switch also clears upstream's zero-copy staging caches; the
  Noah-MP selected water kernel keeps the fork's `hydro` argument on
  upstream's `fast_libm` module key.
- The fork's default-on `smag2d_w_faces` w-stress route is removed in
  favour of upstream 1.2.0's opt-in `smag2d_wfaces`
  (`GPUWM_SMAG_W_STRESS_CACHE=1`); `WOOF_SMAG_W_FACES` is gone. The default
  w stress is the per-point `wrf_smag_hd_w` (10 m urban LES step on an
  A6000: 90.3 -> 104.6 ms; 90.8 ms with the opt-in route).
- New correction `afwa_ptype_cloud_top_intent` (correct-mode FQ18, default
  on; exact mode keeps WRF's literal reading). The AFWA precipitation-type
  cloud-top test `rh .gt. 80 .and. saturation .eqv. .false.` binds
  `.and.` before `.eqv.`, so WRF re-takes the cloud top at every level
  that is not a saturated continuation; the option keeps the evident
  intent (`rh > 80 && !saturation`), the fork's behaviour before the 1.2.0
  sync. `afwa_ptype` takes a `cloud_top_intent` argument; the hex AFWA
  diagnostics pass 0 (WRF's reading).
- Upstream 1.2.x features on Metal: the facade gains `a.data + n`,
  `ndarray(memptr=a.data)`, `degrees`/`radians`, `median` and
  `random.default_rng` (hex compiled AD engine, eddy sponge, GFS v17 AD
  check gates); the df64 error-free transforms are `__woof_df_*` (they
  collided with 1.2.1's df32 cores); the stored-hat smag pair stays off
  while a recording adjoint observes; hex rank processes refuse by name
  off Linux instead of an `AttributeError`.

- Smagorinsky scalar vertical diffusion: `wrf_smag_vd_s_multi` does up to
  eight rows per launch with the row-independent K/density averages and rdz
  formed once per point; word-identical to the per-row `wrf_smag_vd_s` in
  fast and strict numerics (`WOOF_SMAG_VD_MULTI=0` restores one launch per
  row).
- Streamed (`[tiles]`) forecasts copy a tile's lateral boundary tables to the card in one piece per
  step, from a host block packed once per forcing interval, instead of about 48 copies a tile. The words are
  unchanged. `tests/test_step_host_transfers_gpu.py` lists the host transfers a step may make.
- The Smagorinsky w stress (`diff_opt = 2`) reads face deformations stored once
  (`smag2d_wfaces`, upstream's opt-in route) by default: the words are the per-point
  `wrf_smag_hd_w`'s and no memory is added. `GPUWM_SMAG_W_STRESS_CACHE=0` takes that kernel.
- Hex 4D-Var's adjoint sizes each step's tape from free card memory (half of it, at least the old fixed
  4 GiB; `HEX_AD_TAPE_VRAM_GB` sets it), so large meshes no longer copy it to the host and back. Same words.
- New key `inventory_temporal_profiles` (default `"edgar"`): annual
  anthropogenic inventories (EDGAR v8.1) are scaled by month, day of week
  and local hour with EDGAR's published sector temporal profiles (Crippa et
  al. 2020) reduced to ten sector groups in three latitude bands and mixed
  per species by its 2022 sector shares; the annual total is kept exactly.
  Local time is UTC + round(lon/15) h (`"edgar_solar"`: lon/15 h); `"none"`
  restores the constant annual mean. Receipts name the table and its sha256.
- New correction `rhs_ph_specified_x_fourth` (correct-mode FQ17, default
  on; exact mode keeps WRF's form). WRF's `rhs_ph` (h_sca_adv_order 5/6)
  gives a specified or nested domain's x mass columns 2 and nx-3 no
  horizontal geopotential advection (the x fourth-order pickup tests
  open_xs/open_xe only; y's also tests specified). In a fast flow across a
  nest's west edge that drives a 2-dz u/phi mode: the 10 m urban LES leaf
  under a 52 m/s jet blew up at dt 0.1 s and had to run at 0.075 s. With
  the correction a synthetic 10 m nest runs stably at dt 0.1 s (1.29x on
  the tree from dt alone; docs/dev/URBAN-LES-SPEED.md). Words move only in
  those columns.
- `tools/profile_launch_overhead.py --suite urban`: a 10 m
  building-resolving LES leaf (km_opt 2, porous obstacles over a synthetic
  block city, Thompson, no PBL). `docs/dev/URBAN-LES-SPEED.md` measures it
  on CUDA and Metal. The leaf is bound by memory bandwidth, not by kernel
  launches, and the note ranks the dt, depth, microphysics and kernel
  levers.

- WRF-Solar EPS covers every WRF 4.8.1 multiplicative perturbation:
  `pert_mynn` (MYNN, `bl_pbl_physics = 5`; `qke_adv` under
  `bl_mynn_tkeadvect`) and `pert_noah` (Noah, `sf_surface_physics = 2`) join
  `pert_farms`, `pert_deng`, `pert_thom` and `pert_cld3`, and the FARMS,
  Deng and `icloud = 3` hooks run on the WRF route's own schemes instead of
  being refused. Each Add/Remove is held word for word to compiled WRF
  4.8.1 with the pattern injected (`tests/test_wrfsolar_eps_wrf481_oracle.py`;
  the v4.7.1 record reproduces byte for byte on the v4.8.1 tree). `pert_noah`
  with `sf_surface_mosaic = 1` is refused (WRF's Remove sits outside the
  mosaic branch). Hex adds MYNN and Noah seats. New correction
  `eps_deng_w_factor` (FQ16, default on): WRF's Deng Add scales w by
  `pert_deng_t`; exact mode keeps it. Ensemble member `m` runs
  `nens = cfg.nens + m`; `python -m tools.wrfsolar_eps_ensemble` writes and
  runs N members of one trajectory. With `multi_perturb = 0` nothing new is
  built or launched.

- The Pixi model environments (`default`, `cuda12`, `mlx`, `cpu`) run on
  free-threaded CPython 3.14t (conda-forge) and set `PYTHON_GIL=0`. The
  standard-CPython environments become `default-gil`, `cuda12-gil`,
  `mlx-gil` and `cpu-gil`, each locking the same package versions as its
  free-threaded twin. The lock is upgraded with pixi 0.85.0 (for example
  NumPy 2.5.5, SciPy 1.18.1, zarr 3.4.2, icechunk 2.4.0, MLX 0.32.5); the
  `libradtran` and `mpas-oracle` oracle environments are unchanged. The Metal launcher
  builds with nanobind's `FREE_THREADED` option, guards its shared state, and
  builds against MLX 0.32.5's renamed kernel header, so `mlx` takes MLX
  0.32.5. A CI `interpreter` job checks `cpu` and `cpu-gil`. See
  docs/install.md, "Free-threaded Pixi environments".

- Icechunk store output (`--output-format icechunk`, `rw_icechunk`) uses
  ERA5-style variable names, following planetary-datasets'
  `naming.py` convention: `2m_temperature`, `10m_u_component_of_wind`,
  `surface_pressure`, `geopotential_at_surface` (WRF `HGT`, decoded from
  metres through `scale_factor` 9.80665), `potential_temperature` (MPAS
  `theta`). WRF's `T` is `perturbation_potential_temperature`, not air
  temperature. Every renamed array keeps its native name in `source_name`
  and has a `long_name` and `units`. WRF dimensions become `x`, `y`,
  `x_staggered`, `y_staggered`, `model_level`, `model_half_level`,
  `soil_level`; hex cell dimensions keep MPAS's names. The new store's root
  carries `variable_names = "woof.icechunk-names/v1"`. A store without it
  (written before) keeps native names when a run resumes into it, and a
  request that would mix the two is refused. `woof.io.icechunk_names`
  (`open_history`, `era5_view`, `native_view`) reads old and new stores
  with either set of names. The table is `woof/data/icechunk_names.json`,
  generated by `tools/icechunk_names.py`. The writer's ABI marker gains
  `names=woof.icechunk-names/v1`, so an older `rw_icechunk` is refused
  rather than writing native names. The netCDF wrfout is unchanged.

- `woof_kpp_surface_flux_time_level` (correct-mode finding FQ14, MPAS-Ocean
  with `config_use_cvmix_kpp`): v8.4.2's `ocn_compute_KPP_input_fields`
  reads `activeTracers` at time level 1 whatever the current level is.
  `'current'` (correct mode, the default) reads the current level;
  `'level1'` (exact mode) is v8.4.2's word for word. `config_use_cvmix_kpp`
  on with `config_use_cvmix` off is now refused by name (v8.4.2 ignores it
  silently).

- Initial snow cap is 2000 kg m-2, not 5000: WRF 4.7.1/4.8.1 and MPAS 8.4.2
  `NOAHMP_INIT` cap SNOW at 2000 mm (SNOWH scaled, density kept). The 5000
  was Noah-MP's in-model glacier limit (`SWEMAXGLA`, now its own constant
  `woof.core.noahmp_snow.SWEMAXGLA_KG_M2`), mis-cited as the init cap. Applies
  to the WRF path (`cap_snow_water`), the SNODAS glacier-pixel cap, and hex
  (`rw_mpas_init` caps.rs, `woof.hex.init_caps`).

- `diff_metrics_seam_slope` (correct-mode finding FQ12, read where WRF's
  mixing package runs on a periodic axis): WRF's `compute_diff_metrics` leaves the top w level's slope at a
  periodic seam at zero. On (correct mode, the engine's previous
  arithmetic) the slope is filled; off (exact mode) the smag kernels and
  the WRFPLUS diffusion TL/AD take WRF's cold seam word for word, and the
  WRFPLUS diffusion fixture grades the seam words it used to mask.
- Eclipse on split runs: a `[devices]` (or tiled) forecast whose window
  meets a pinned eclipse no longer refuses its first frame with
  `ShortFrameRefused(['ELAT_TRACK', 'ELON_TRACK'])`; the centre-line
  scalars are read off their carried planes. Each buffer's eclipse shadow
  now follows the gathered geography; with a radiation adapter holding its
  grid on the host or in FP64 (legacy RRTMG, the RRTM/Dudhia pair) it
  stayed at the buffer's neutral point, so ECOBSC, ECMASK and the dimmed
  shortwave were wrong when split.

- `pd_adv_west_courant` (correct-mode finding FQ13, read where
  `moist_adv_opt = 1` runs on a specified or nested domain): WRF's `advect_scalar_pd`
  forms the second-order west face's Courant number as `(ru/mu)*dt/dx`,
  every other face as `ru*dt/dx/mu`. On (correct mode) the west face takes
  every face's order in the strict primal (`pd_fluxes`, CUDA and Metal) and
  the WRFPLUS PD TL/AD together, so a mirrored flow gives the mirrored
  fluxes; off (exact mode) both are WRF's and WRFPLUS's word for word and
  the WRFPLUS PD fixture still matches. The default build never carried
  WRF's order there.

Merged upstream WOOF 1.1.5 (with 1.1.4). Where upstream built a feature the
fork already had, upstream's keys and flags are now the only ones:

- Wind farms: `wind_farm_scheme`, `wind_farms` (and `--wind-farms`),
  `windfarm_tke_factor`. The fork's WRF v4.7.1 Fitch scheme is
  `wind_farm_scheme = "fitch_wrf"`, reading `wind_farms` as a WRF
  `windturbines.txt`, a `windturbines-ij.txt` (WRF's `windfarm_ij = 1`) or a
  woof turbine table with turbine-library curves; it writes WRF's `POWER`,
  runs on hex's unequal-area cells (`--physics wind_farm_scheme=fitch_wrf
  --physics wind_farms=FILE`), and `woof import-namelist` selects it for
  `windfarm_opt = 1`. The `windfarm_opt`, `windfarm_ij` and
  `windfarm_turbine_file` config keys are gone.
- Icechunk: `woof go` exports through `--output-format netcdf,icechunk` /
  `--icechunk-store` (`[output] formats` / `icechunk_store`). `--icechunk URL`
  and `[output] icechunk = {...}` are gone; `[output]
  icechunk_delete_after_commit` (or `--icechunk-delete-after-commit`) and
  `icechunk_domains` carry the fork's delete-after-commit backpressure and
  domain subset, and `{name}` in the store is the `[experiment] name`.
- LES nests: upstream's `--les-below-m`, `--les-closure` and
  `--les-inflow-seeding`; a tree suite whose nests run PBL off is still
  counted as LES in the gray-zone advisory.

New:

- The WRF dry-step adjoint's step (`woof.grad.wrfplus.model`) now covers
  diff_opt 1 / km_opt 4 mixing on a moist state as well: the qv, qc and
  qr rows of the time-t species with the time-t Kh and the first
  acoustic loop's muts (`add_scalar_coordinate_wrf`), held as each
  species' source on every stage, and qv's boundary capture starting from
  its row on a specified domain. The binary32 base reproduces
  `dycore.step` word for word. The forecast path is unchanged.

- The WRF dry-step adjoint's step (`woof.grad.wrfplus.model`) now covers
  diff_opt 1 / km_opt 4 horizontal mixing on a dry state, periodic or
  specified: the deformation, smag2d_km and the u, v, w and theta rows
  of the time-t fields into the held tendencies, their map-factor
  coupling (after the folded relaxation on a specified domain) and their
  add on every stage. The binary32 base reproduces `dycore.step` word
  for word. Other mixing packages and a
  resumed diff_opt 1 state without its initial theta
  (`diff1_theta_initial`) are refused, and so are passive tracers
  (tracer_opt, madwrf_opt 2) on any step. The forecast path is unchanged.

- The WRF dry-step adjoint's step (`woof.grad.wrfplus.model`) now covers
  a moist state without microphysics (qv, qc and qr): calc_cq, the moist
  pressure gradient, buoyancy and diagnosis, sumflux and the non-PD
  scalar update, qv's boundary capture and spec_bdy_final, and
  flow_dep_bdy for qc and qr, in the strict primal's order. The binary32
  base reproduces `dycore.step` word for word. The forecast path is
  unchanged.

- The WRF dry-step adjoint gains the diff_opt 1 horizontal-diffusion rows
  (`woof.grad.wrfplus.diffusion.hd_tl/hd_ad`): u, v, w, theta (its
  departure from the initial field) and scalar tendencies of the field,
  the coefficient and the column mass, tangent-linear and adjoint,
  checked against WRFPLUS 4.7.1. The step bindings above bind them: the
  u, v, w and theta rows, and the scalar row for qv, qc and qr.

- The WRF dry-step adjoint gains the diff_opt 1 / km_opt 4 coefficients
  (`woof.grad.wrfplus.diffusion`): the deformation and `smag2d_km`'s
  xkmh/xkhh, tangent-linear and adjoint, checked against WRFPLUS 4.7.1.
  The step binding above binds them. The forecast path is unchanged.

- The WRF dry-step adjoint's lateral-boundary rows (`woof.grad.wrfplus.lbc`)
  gain the moist ones: qv's rk_step-1 relaxation capture and its
  spec_bdy_final, and WRF's flow-dependent boundary for hydrometeors
  without a table. The binary32 base reproduces woof's strict primal word
  for word. The moist step binding above binds them. The forecast path
  is unchanged.

- The WRF dry-step adjoint (`woof.grad.wrfplus.scalar`) gains moist
  scalar transport: WRF's sumflux and one species' non-positive-definite
  rk_scalar_tend + rk_update_scalar, with the specified ring and the held
  boundary tendency. The binary32 base reproduces woof's strict primal
  word for word. The moist step binding above binds it. The forecast
  path is unchanged.

- The WRF dry-step adjoint (`woof.grad.wrfplus`) gains its first moist
  pieces, for WRFDA's moisture control: the TL/AD of `calc_cq` (qv, or
  qv, qc and qr), of the pressure gradient's cqu/cqv factor, and of the
  moist buoyancy (`moist_mode` 1). Each is checked against woof's strict
  primal word for word in binary32. The moist step binding above binds
  them. The forecast path is unchanged.

- The WRF dry-step adjoint's diagnosis (`woof.grad.wrfplus`
  `calc_p_rho_phi`) takes qv as an active input on a moist state, through
  WRF's `qvf = 1 + rvovrd qv`. It is checked against woof's strict
  primal word for word in binary32. The moist step binding above binds
  it. The forecast path is unchanged.

- The WRF dry-step adjoint's window (`woof.grad.wrfplus.window.Window`)
  can linearise about a supplied trajectory, as WRFPLUS does about the
  nonlinear run's states: `forward(trajectory=states)` takes the state
  each step starts from (a woof forecast with physics through
  `trajectory_state`, or WRF's own), and `tl`/`ad` linearise step k about
  `states[k]` instead of the window's own dry rerun. The forecast path is
  unchanged.

- The WRF dry-step tangent-linear and adjoint (`woof.grad.wrfplus.model`
  and `window.Window`) now cover specified lateral boundaries, which
  regional 4D-Var needs. The step binds the stage-1 relaxation fold, the
  per-stage specified and relaxation rows, `advance_specified_phi_w` in
  every substep, `spec_bdy_final`, and WRF's mu halo on rk_step 1's
  boundary faces. Its binary32 base reproduces strict `dycore.step` word
  for word. The interval's boundary tables are inputs: the TL takes their
  perturbation and the adjoint returns theirs, and `lbc_from_ends` (with
  its adjoint) builds WRFDA's `var4d_lbc` perturbation from the interval's
  ends. Nested domains, a bound
  boundary clock, relax_w, DFI forcing, streamed seams and a window
  crossing a boundary interval are refused by name. The forecast path is
  unchanged.

- Noah-MP is recorded as following WRF 4.7.1's Noah-MP submodule (e5c0859),
  at the user's request. No forecast answer changes, because the default
  already computes what e5c0859 computes. Of e5c0859's edits to the code
  WOOF transcribes:
  - SNOW_AGE moving out of the sunlit branch (ALBEDO and the glacier albedo)
    is already the default, `noahmp_snow_age = "wrf_470"`;
  - NOAHMP_GLACIER returning HCPCT for the driver's SOILENERGY/SNOWENERGY
    integrals is what the glacier port already did; it was documented as a
    departure from 4.6.1's stale local and now matches e5c0859;
  - SFCDIF2's new PSLMS/PSLHS are dead, because `ILECH = 0`;
  - `calculate_soil` and the irrigation table reader change no arithmetic.
  `noahmp_snow_age = "wrf_461"` stays available for WRF 4.6.1's behaviour.
  The WRF-Hydro, Noah `-DWRF_HYDRO`, Noah-MP `WRF_HYDRO` and ocean-coupler
  lanes are pinned to WRF 4.7.1.

- A live nest can carry its own eta ladder (WRF `vert_refine_method = 2`): a
  `[[domain]]` names `eta_levels` under the tree's shared `p_top`,
  `hybrid_opt` and `etac`. The parent forces it every parent step through
  WRF's vertical interpolation and its rebalance of `t`, QV and `ph`, ported
  as one GPU unit and a binary32 CPU twin that both match WRF v4.7.1's Fortran
  word for word (`tools/vert_nest_wrf471_oracle`). A nest born from its parent
  is interpolated the same way. A nest prepared from the analysis is built on
  its own ladder directly. WRF namelists with `vert_refine_method = 2` and
  per-domain `e_vert`/`eta_levels` import. Feedback, moving, spawned, split
  and streamed edges, and a nest with a different microphysics scheme, are
  refused by name. A tree whose nests name no ladder of their own is
  unchanged: its RunConfigs, fingerprints, checkpoints and caches are the
  same.

- `woof downscale --child-levels` takes two more spellings: `eta:LIST|FILE`, an
  explicit child eta ladder (a comma list or a file such as one
  `python -m woof.vertical_bands --write` makes), and
  `bands:NZ,LO:HI:N[:agl],...`, a band-biased ladder laid out under the
  archived parent's model top and over its median ground. The child still
  shares the parent's `p_top`, `hybrid_opt` and `etac`, so the conservative
  remap is unchanged. `N,STRETCH` and runs that name no ladder are unchanged.

- `woof track splice` joins a stack of grids. The coarsest covers the whole box at
  every height; finer ones cover smaller footprints below cutoff heights. Each
  point is answered by the finest grid that covers it, laterally beyond its
  edge zone and below its cutoff, falling back to the next coarser grid, with
  optional linear blends across `--lateral-blend-cells` and `--blend-m`. Grids
  are given as `--parent`/`--child`/`--splice-height-m`, or as any number of
  `--tier PATH[,CUTOFF_M]`, coarsest first. `--path` samples every fix of a
  time/lat/lon/height path (CSV, JSON or an Icechunk group) and states each
  join's continuity, vertical and lateral. `--fields-out` writes each finer
  grid's frames merged with the coarser ones, plus `SPLICE_WEIGHT`, in wrfout
  layout for the Icechunk group writer. It reads finished history only; no run
  changes.

- `windfarm_opt = 1` runs WRF v4.7.1's Fitch wind-farm scheme in the
  forecast, so a farm's wakes reach the cells downstream. Each turbine of
  `windfarm_turbine_file` (a woof turbine table, or WRF's own
  `windturbines.txt`/`windturbines-ij.txt` and `wind-turbine-N.tbl`) is an
  elevated momentum sink and a TKE source over the levels its rotor
  sweeps, added after MYNN in the PBL slot as WRF's PBL driver adds it.
  The driver's PBL step matches the pure kernel word for word, and the
  kernel matches WRF's Fortran. History gains WRF's `POWER` (W per cell),
  also in the `windfarm` preset. `windfarm_ij` and `windfarm_tke_factor`
  import from WRF namelists. MYNN is required; moving, spawned, streamed
  and multi-device domains are refused by name. Checkpoints bind the
  turbine file's bytes. Off by default: nothing is built or launched, and
  checkpoints, fingerprints and prepared bundles are unchanged. The
  layout's duplicate GPU `dragcof` kernel is retired; the CPU table writer
  stays.

- `--source ukv`: the Met Office UKV (UK deterministic 2 km), 33 pressure
  levels to 10 hPa, from two anonymous stores. A window inside the Source
  Cooperative Icechunk archive (2024-01-01 00Z to 2025-08-13 22Z, each
  hour's own analysis) is read from it; any other window is read from ONE
  run of the Met Office's open-data bucket (a rolling two years), the
  newest run whose leads hold every valid time and that has posted them
  all. The 03Z and 15Z runs reach T+120, three-hourly past T+54, so a
  window longer than 54 h takes `--cadence 3`. `woof fetch --source ukv
  --area ...` regrids the window from the UK Lambert azimuthal equal-area
  grid to a regular 0.02-degree grid over the area plus 0.25 degrees,
  writes earth-relative wind components (the directions were measured to
  be true-north) and one CF NetCDF per hour; the packaged profile
  `ukv-sc-netcdf-v1` decodes them. Neither store has soil or sea ice: each
  file carries the same hour's ERA5 land-sea mask, sea ice and soil
  column (Google's ARCO copy), or GFS 0.25-degree's past ERA5's last
  published hour, on Noah's four layers by nearest index, and one terrain
  (a live run's orography; in the archive, which publishes none, the
  first hour's surface pressure on its own levels). Domains off the UKV
  grid, windows no store serves and runs still posting are refused by
  name, and an interrupted fetch resumes hour by hour. Archive values are
  float16, so temperature steps 0.125-0.25 K and height 16 m above about
  100 hPa; the live objects are float32.

- `woof track plan` writes a nested, track-following `woof go` run for
  any 3-D path (time, lat, lon, height). It reads the path with the
  `woof track inspect` column options. It builds a 1.5 km / 300 m / 100 m
  tree with the `woof domain` machinery: d01 covers the path's envelope
  plus a margin, and d03 is born from d02 an hour before launch and writes
  history only in flight. The column has 256 band-biased levels, and the
  model top sits 7 km above the path's peak. Only d03 is exported to
  Icechunk. Each run also gets a `plan.json` with cells, GPU memory,
  cell-steps, a wall-time range and output volume, and, with
  `--job-json`, a `woof.go-job.v1` document, inline or by URL under
  `--inputs-prefix`. Several paths, or a folder, plan in one call with
  `--names-from stem`. Where this woof has no track itinerary, LES-nest
  tree suite or lean track history preset, the plan uses static nests,
  explicit nest physics keys or the `minimal` preset, and its notes say
  so. When the source was picked automatically and its column stops below
  the model top, the plan falls back to GFS. A window the source serves
  only three-hourly (UKV past T+54) is planned and fetched on 3-hour
  boundaries. A path too fast for the relocation cadence is refused with
  a cadence that works.

- A delayed nest can now be born from its live parent. Set
  `start_from = "parent"` on a `[[domain]]` whose `start_time` is later
  than its parent's, and `woof go` interpolates the parent's state onto
  the nest's own grid and terrain at that instant (WRF's nest
  initialization from the parent, with the terrain blend, `adjust_tempqv`
  and `press_adj`), with the parent's land state and accumulated rain. A
  long coarse spin-up can then feed a short fine one, without fetching an
  analysis at the nest's start or landing that start on a forcing seam.
  Each birth is recorded in `nest_birth_receipts.jsonl`. A resume after
  the birth births the nest again before restoring the checkpoint.
  Measured on an RTX A6000 with a 1.5 km / 300 m / 100 m HRRR tree whose
  100 m nest started 10 minutes in: the nest wrote nothing before its
  start, its first frame matched its parent's window (mean T, MU, PSFC
  and T2 within 0.002 K, 0.002 Pa, 0.09 Pa and 0.002 K), d01 and d02 were
  bit-identical to the same run without the nest (one-way), and a resume
  from a checkpoint after the birth was bit-identical to the unbroken run.
  `woof run`, `woof stream`, the wrfinput/met_em doors, the stock-WRF
  export, streamed parents or nests, and moving nests refuse it by name.

- A nested tree split across cards with `[devices]` is no longer drained
  to the host at every parent step. The nest coupler now reads only its
  windows from the slabs: the nest's boundary frame and the parent's
  donors for forcing, and the nest's footprint for feedback. Two-way
  feedback writes the parent's restricted rectangle back to the slabs the
  same way. The next sweep no longer copies the whole store back to every
  slab. With `feedback = 0` the nest is never drained for coupling. This
  covers a resident parent over a split nest and a split parent over a
  split nest. On a stand-in for the one-card proof tree (288 x 288 parent,
  216 x 216 nest, 49 levels, two slabs on one RTX A6000), both roads gave
  bit-identical carriers and digests in all four shapes. Drains and copies
  back per parent step fell from one per split grid to zero. The
  split-parent, split-nest, `feedback = 1` run was about 1.4x faster
  (21.5 and 19.0 s down to 14.4 and 13.3 s). `WOOF_SPLIT_NEST_DRAIN=1`
  brings back the drain road for comparison. See
  [One forecast across cards](docs/public/MULTIGPU.md#nested-trees).

- The per-step health check no longer makes the CPU wait for each step
  to finish. Before, every step ended with a blocking read of its health
  result (NaN, a collapsed model layer, and each physics scheme's status
  word), so the next step could not be queued until the GPU had drained.
  Now the result is copied to page-locked memory asynchronously and
  checked once the next step is queued. Every pending result is still
  checked synchronously before a history frame, a checkpoint, a stop,
  history or restart boundary, a relocation, a delayed nest start, an
  adaptive step choice, and the end of the run, so a bad step never
  reaches a wrfout or a checkpoint. A failure names the step that went
  bad and says it was detected one step late. In strict mode the run
  stops before the failed step's clock advances; in lagged mode it stops
  at the end of that step. Results are bit-identical.
  Measured on an RTX A6000 that two other forecasts kept at 100%
  utilisation, with 5 interleaved runs per mode. Final state, every
  history instant and every checkpoint instant were bit-identical
  between jacob/main, strict and lagged. On a 100 x 100 x 50 WSM6
  domain the median step fell from 36.4 ms to 34.2 ms (6%). On
  40 x 40 x 30 (dry and WSM6) and 100 x 100 x 50 (dry) the differences
  were within run-to-run noise (+/-20%). There, a step takes about
  1.3 ms to queue but 4-13 ms to run on the shared card, so the CPU was
  not what limited them.
  `--health-check strict` on either prepared runner, or
  `WOOF_HEALTH_CHECK=strict`, checks every step synchronously as before.
  `--health-debug` and `[tiles]` streamed domains always check strictly.
  The receipt's `health_check` block records the mode and the counts.
  Also:
  - The every-fourth-step full-state check uploads its descriptor
    tables only when they change. It used to make seven blocking
    uploads each time. Away from a mandatory boundary it is lagged too.
    A lagged report has the same phase, field, index and status bits;
    only the first bad value is read a step later, and the report says
    so.
  - The adaptive controller of a nested tree reads every domain's CFL
    with one synchronisation per root step instead of one per domain.
  - While lagged, the scheme status words go through the existing
    health ledger, as under `[tiles]` graph capture. The carrier check
    reads the land/ice footprint only when it is about to refuse, so an
    all-water domain is checked exactly as in strict mode.
  - The single-domain `integrate_prepared_case` loop (`woof run` without
    an adaptive clock, and ensemble members on that route) is unchanged.
  See docs/public/PROGRESS.md.
- The model step no longer stops to read back each scheme's health check.
  The microphysics, YSU and Kain-Fritsch status words, validated scheme
  outputs, the surface-radiation carrier finiteness check and MYNN's input
  and output guards now record their verdicts on the GPU. The step reads them
  once, at its end. It raises the same exception type with the same message,
  plus a note that the check failed earlier in the step. An all-water domain
  is checked as before.
  - An ordinary step of the wind-farm suite (Thompson, MYNN, Noah, RRTMGP)
    now has 1 blocking read instead of 7, plus the run loop's stability
    check.
  - Measured on a shared RTX A6000, the step is 1.34x faster at 48,000
    cells, 1.19x at 0.49 M and 1.06x at 1.96 M cells.
  - Results are bit-identical.
  - RRTMGP's input guard, Grell-Freitas, WDM6 and the urban models still
    read straight away.
  - `WOOF_HEALTH_READBACK=immediate` restores the per-check reads.
  - Run receipts record the mode and counts under `health_readback`.
  - Inside the lagged health check above, the step uses that check's
    ledger and does not read at its own end. MYNN's guards now go through
    either ledger.

  The study behind this change is in
  docs/dev/perf-launch-overhead-20261015.md. It reports per-step launches,
  host syncs, GPU-busy time and the CUDA-graph headroom. It also proposes a
  new per-step cost for the hindcast cost model.
  `tools/profile_launch_overhead.py` and `tools/launch_profile/` are the
  CUPTI-based profiler used for it.
- History frames leave the model loop sooner. Every file stays
  byte-identical, and the output identity (SHA-256) is the same value.
  - Resident domains: the frame's fields are copied device-to-device into
    buffers the writer keeps, on the model's own stream. A side stream copies
    them to the host. The model no longer waits for the whole host copy of
    each frame. The buffers are used only inside the room the run's priced
    memory plan leaves on the card (at most 4 GiB per writer). Otherwise the
    old fenced copy is used, and the receipt names the reason (`unpriced`,
    `outside-priced-plan`, `over-cap`, `device-allocation-failed`,
    `disabled`).
  - `[tiles]` host-store domains: the frame is snapshotted with one host
    memcpy, inside the asynchronous checkpoint's host-RAM budget. The model
    sweeps on while the frame is written, instead of draining the netCDF
    write between two sweeps. Otherwise: views and a drain, with the reason
    `insufficient-host-ram`.
  - The Rust writer hashes each tape while writing it, so the output
    identity no longer reads every finished file back. This needs the
    rebuilt `netcdf-writer`; an older library falls back to the re-read, by
    name. `WOOF_OUTPUT_IDENTITY_VERIFY=1` re-reads anyway and refuses a
    disagreement.
  - The process-wide netCDF lock now covers only the netCDF4 validation
    reopen of a Rust-engine tape, so nested domains' tapes are written at
    the same time. The netCDF4 engine keeps its whole-session lock.
  - `[output] history_queue_depth` (or `WOOF_HISTORY_QUEUE_DEPTH`) lets a
    domain queue more frames, capped so their page-locked copies fit host
    RAM. The page-locked pool is released at the writers' drain points.
  - `woof hex forecast` writes its history files (netCDF, zlib, stamps,
    hash) on a background thread. The capture and its physical gate stay
    on the model thread, so refusals land on the same step.
    `woof.hex.output.AsyncHistoryWriter` is the reusable writer.
  - The run receipt's `history_writes` block records each domain's copy
    mode and reason, the queue depth, the identity mode, the lock scope and
    the per-frame model-loop stall. `WOOF_ASYNC_HISTORY=off` restores every
    old path. See OUTPUT-VARIABLES.md, "How a history frame leaves the
    model".
  - Measured, with other forecasts sharing the card, so read these as
    rough. The case is a nested 1 km + 333 m Greenland run (180x144x37 and
    90x72x37), 300 s, history every 30 s (22 files). Old and new runs were
    interleaved, three of each, and these are medians.
    - `[tiles]` host store: the model-loop time per 1 km frame fell from
      243 ms to 20 ms. History submits per run took 4.73 s, now 0.59 s.
    - Resident: frames are small here, so submits per run went only from
      0.35 s to 0.25 s. The 1 km producer-stream stall per frame fell from
      11 ms to 2.8 ms.
    - The loop wall time moved by less than the run-to-run noise.
    - Every wrfout was byte-identical between old and new. The streamed
      identities equal the SHA-256 of the files.
    - Hex: a harness on real 24k-cell x 80-level frames, not a full
      forecast (that needs more GPU memory than the test cap). Model-thread
      time per frame fell from 1.7-2.0 s to under 1 ms, with byte-identical
      files.

- Checkpoints no longer stop the forecast while they are written. The
  device state is copied into page-locked host memory on a side stream.
  The model goes on stepping, and a background thread writes, `fsync`s and
  renames the set. On a 294 x 506 x 256 domain each hourly checkpoint used
  to stall the loop for a median 386 s with the GPU idle (35% of the run).
  A checkpoint becomes the resume point (`last_checkpoint`, the step log,
  retirement of older sets) only once it is durable. At most one is in
  flight; if the next comes due first, the model waits and says so.
  Every exit, including a failure or a signal, finishes or removes the
  checkpoint in flight, and a failed write publishes nothing. History
  frames are no longer drained before each checkpoint; the root member
  is published only after the frames at or before its instant are
  durable. The archives are the synchronous archives (same members,
  order and header, apart from `created`), and results are bit-identical.
  `[output] async_checkpoints = false` or `WOOF_ASYNC_CHECKPOINTS=0` turns
  it off. A checkpoint is written synchronously, with the reason printed
  and recorded, for a `[tiles]` streamed domain, the sealed forcing
  extension, a state on several GPUs, too little host RAM, or no
  page-locked memory. The receipt's `checkpoint_writes` block records the
  mode, any fallback reasons, and each checkpoint's model-loop stall. See
  PREPARED-RESTART.md.
- The synchronous checkpoint writer copies one member at a time through
  one reusable page-locked buffer instead of copying the whole state to
  the host first. The files are byte-identical. On a 1.5 GiB test state,
  peak host RSS during the write fell from 1552 MiB to 78 MiB above the
  process baseline, and the write took 6 s instead of 12-17 s. The setup
  fingerprint and forcing-prefix rows in each header are cached per
  boundary inventory instead of rehashing every boundary table at every
  checkpoint, and the digests hash arrays in place instead of through a
  `tobytes()` copy.
- `woof go` can export history frames to Icechunk while the forecast runs.
  Set `[output] icechunk = { url = "s3://..." }` in the config (also
  `gs://`, `file://` or a directory), or pass `--icechunk URL`. Before,
  the export started only after the forecast had finished: for the 48 h
  UK run (289 frames of about 3 GB each) it took another 14 hours. A
  separate process, at `nice` 10, now polls the run's `ready/` markers.
  It writes each frame into group `dNN` of the repository (one group per
  domain, one commit per frame), compressed with Blosc zstd+bitshuffle.
  The model never waits on the exporter.
  `go` waits for the export to finish before it reports the run done, and
  prints progress and lag while it waits. If the export is incomplete
  (the exporter could not start, crashed, or a frame was refused), the
  forecast still completes. `go` then names what is missing, prints the
  command that finishes the export, and exits 73.
  `woof icechunk-export PATH` finishes such an export, or exports run
  folders after the fact; it exits 0, 1 (store failure) or 2 (refused).
  - Each group's time axis grows from its first frame.
  - A field first written after t=0 (`REFL_10CM`) is created on the frame
    that first carries it, and is NaN before.
  - A resumed run's folder continues the same groups. Where a valid time
    is in both runs, the newer file wins (`frame_published_unix_ms`), so
    there are no duplicates. Re-running an export commits nothing.
  - `s3://` and `gs://` URLs are committed directly, with conflict
    retries. A local repository can still be synced afterwards.
  - Progress, lag and the final receipt are in
    `<run>/icechunk-export/status.json`.
  - Measured on a 40 x 40 x 30 HRRR case (21 frames), alternating runs
    with and without the export: the median model step was 0.0525 s in
    both. The live store equalled an export of the same files made after
    the run.
  - `woof.energy.icechunk_store.write_gridded_segment` gains
    `extend_axis`, `add_variables`, `on_existing="newer"` and
    `write_threads`. With 4 threads, a 540 MB frame took 3-6.5 s instead
    of 11-15 s. Every gridded group now records
    `frame_published_unix_ms`. The writer's netCDF reads take the
    process-wide HDF5 lock.
  - A `[[domain]]` `output = { ... }` table refuses `icechunk` by name:
    one repository holds every domain.
  - See docs/public/PROGRESS.md and docs/energy-hindcast/icechunk.md.

- `woof multi-run` binds a prepared run to its preparation itself. A
  module-form run (`woof.prepared_single_domain_forecast` or
  `woof.prepared_domain_tree_forecast`) needs no hand-copied digests. At plan
  load the declared `--prepared-root` is bound as `woof sim` and
  `woof go --prepared-root` bind it: the sealed proof (or tree receipt and
  config digest), or the head of a chained preparation still being prepared.
  The digests are inserted into the argv, and the single-domain runner's
  absent `--source` comes from the bundle. Digests a plan gives are kept and
  must equal the derived ones; a mismatch refuses the plan, naming both. A
  head pinned on a sealed chained preparation is accepted when it is the head
  its proof records. A mapped single-domain preparation's declared
  experiment config and WPS namelist must be the bytes its
  `execution_inputs` record, or the plan is refused, naming the file that
  still matches. The summary records each
  run's `prepared_binding` (every digest marked `derived` or
  `given, verified`) and the plan's argv as written (`plan_arguments`).
  `woof multi-run --dry-run` prints the bound plan as JSON without touching a
  device or claiming anything. A child that fails now prints the last line of
  its log beside its exit code.
- GPU kernel caches are shared and persistent across `woof multi-run` runs
  and `woof energy worker` slots and jobs. Before, every child started from
  a new, empty CuPy and CUDA cache and recompiled every kernel (typically 1-3
  minutes per run, per job). By default children now use the cache an
  ordinary `woof run` uses, so only the first run on a machine compiles.
  `[cache] kernels = "shared" | "per-run" | "<dir>"` (multi-run plan),
  `woof multi-run --kernel-cache shared|per-run|DIR` and
  `woof energy worker --kernel-cache shared|per-slot|DIR` choose. `per-run`
  and `per-slot` restore the old isolation for cross-device comparisons and
  forensics. Temp directories, outputs and GPU locks stay per child.
  CuPy writes cache entries atomically (temporary file and `os.replace`,
  SHA-1 checked on read), so concurrent writers are safe; the receipts record
  the mode, the paths and this basis.

- `woof multi-run` can now pack several ordinary forecasts onto one GPU. Set
  `[devices] runs_per_gpu = N|"auto"` in the plan or pass
  `--runs-per-gpu N|auto`. `auto` allows at most 8 runs per card. The default
  of 1 is the old behaviour: a second run on a card is refused.
  Each run is priced before anything is claimed, the way `woof check` and its
  own `woof run` supervisor price it. A run starts when three things hold:
  its card has fewer than N of the plan's runs; the live siblings' priced
  peaks plus its own plus a margin fit the card's NVML total; and its priced
  peak plus the margin fit the card's measured free memory, less the growth
  its siblings may still make. The margin is `mem_margin_gib` or
  `--mem-margin-gib`, default 1 GiB.
  Memory used by other processes, such as a forecast already on the card,
  reduces what is admitted. A run that does not fit waits for a sibling to
  finish. A run that does not fit while none of the plan's runs hold its card
  is refused as `not_admitted`, and the other runs continue. A run whose priced
  peak can never fit its card refuses the whole plan before anything is
  claimed, naming the run.
  Each child keeps its own caches and gets its own `WOOF_GPU_LOCK_ROOT`, and
  its supervisor still runs the measured shared-GPU admission itself. The
  multi-run holds each packed card's machine-wide UUID lock, so no other woof
  run starts beside the packed runs. A card whose lock another forecast
  already holds is shared by measurement.
  `--mps` (or `[devices] mps = true`) runs the CUDA MPS control daemon.
  The receipt's `packing` block records card totals, priced peaks and their
  basis, and every admission event with measured used and free memory.
  The MPS daemon code now lives in `woof/gpu_packing.py`, shared with
  `woof energy worker --mps`. See docs/public/HARDWARE.md, "Several runs on
  one card".
- `woof energy worker --slots-per-gpu N|auto` runs several hindcast jobs
  on one GPU. A slot claims only a job whose declared
  `resources.gpu_mem_gib` fits beside the card's live reservations plus a
  margin (`--mem-margin-gib`, default 1 GiB). A job that declares nothing
  costs the whole card unless `--default-job-mem-gib` is given. An idle
  card admits any one job.
  `auto` = min(8, card memory / 3.4 GiB, CPUs per GPU). One worker still
  owns a card, a slot's reservation lives as long as its runner, and each
  runner's `woof run` locks under its own `WOOF_GPU_LOCK_ROOT`.
  The default of 1 is the old behaviour.
  `--mps` starts (or reuses) the CUDA MPS control daemon, so packed
  slots' kernels run concurrently instead of time-slicing. Its pipe and
  log directories go under `--mps-dir`, and it is stopped on exit. The
  worker refuses when `nvidia-cuda-mps-control` is missing.
  `woof energy hindcast plan` records each job's priced GPU memory: the
  wrf-nests planner's priced peak, the wrf-tiles fit ceiling, or `null`
  without a card. `woof energy estimate --slots-per-gpu N|auto [--mps]`
  prices packing with a stated utilisation curve and band. In the
  worldwide example, `auto --mps` on p5 cuts GPU-hours from 395k to 197k
  (106k-697k); this is an estimate, and nothing packed has been timed.
  The deploy renderers pass `slots_per_gpu`/`mps` to all four backends,
  and k8s also gets a commented device-plugin MPS sharing example. The
  container entrypoint reads `WOOF_SLOTS_PER_GPU` and `WOOF_ENABLE_MPS=1`.
  Queue claims gate on dependencies and then on memory; `kind: prefetch`
  jobs declare `gpu_mem_gib = 0` and never reserve or wait for a card.
  `woof energy worker` now also takes the queue as `--queue URL`, the form
  the renderers and the entrypoint already wrote.
  See docs/energy-hindcast/queue-worker.md.
- Hindcast forcing cache: `woof energy hindcast plan --forcing-cache URL`
  (`s3://`, `gs://`, `file://` or a path) fetches each (source, cycle)
  once instead of once per cluster. Every table-route source (Met Office
  global, ECMWF open data, HRRR native, RAP, ICON, ...) gets one prefetch
  job per cycle (`kind: prefetch` in `woof-energy.hindcast-job.v1`), and
  each forecast job of that cycle carries `forcing` and `depends_on`
  (job ids unchanged). `woof energy hindcast prefetch DIR` (or the queue)
  runs the cycle's `woof fetch` once and publishes it to a
  content-addressed cache (`woof-energy.forcing-cache.v1` entries, sha256
  blobs, idempotent, create-only). Before running, `run-local` (and
  `woof energy hindcast mirror JOB`) copies the objects the job's own
  fetch would download into the exact folder `woof go` picks, sha256
  verified, with the receipts `woof fetch` writes
  (`woof.fetch_routes.adopt_verified_objects`), so the job's fetch reuses
  every object and asks no host; anything the cache lacks is fetched by
  the job and listed in `forcing-mirror.json`. Sources whose fetch crops to
  the cluster's area (`gfs`, `gdas`, legacy `hrrr`, `era5`) are marked
  `direct` with the reason. `woof energy queue` claims a job only when its
  queued dependencies are done or dead, and pushes and tries prefetch jobs
  first. `woof energy estimate` adds a `forcing` section: downloads per
  job versus per cycle, measured per object, with GPU-slot time, requests
  and cache storage priced per offer (for the worldwide year about 2,080
  TB and 4,331 slot-hours avoided; every rate an assumption). See
  `docs/energy-hindcast/forcing-cache.md`.
- `[output] preset = "windfarm"` writes only 2-D planes for a wind-farm
  reanalysis: the hub-height wind and its interval MAX/MIN/MEAN, new
  hub-height scalars `T_HUB`, `P_HUB`, `RHO_HUB`, `QV_HUB`, `QC_HUB`,
  `QR_HUB` and `QNC_HUB` (interpolated by the in-model hub diagnostic on
  the GPU at each frame, linear in z like the wind; a CPU NumPy
  reference matches the kernel bit for bit except T/RHO, within 2 ulp),
  the near-surface state, boundary-layer and surface-flux fields,
  precipitation accumulators, the gust family and the georeference. It
  is the one preset without the structural `T`/`PHB` volumes, needs
  `hub_wind`/`hub_heights_m`, and lists a reason for every field
  (`woof.io.history_selection.WINDFARM_FIELD_REASONS`). At six hub
  heights a frame is 99 planes, against about 700 for `energy` and
  2,240 for `full` on the hindcast's 49-level leaf. The hub scalars are produced only
  when a selection names them, so existing `full`/`energy` hub-wind runs
  write what they did before
  (docs/energy-forecasts.md#wind-farm-output-without-3-d-volumes-the-windfarm-preset).
- `woof energy extract` builds `forecast.v1` from the hub planes when the
  history has no `PH`/`PHB`: winds from `WSPD_HUB`/`WDIR_HUB`,
  `air_temperature` and `air_density` from `T_HUB`/`RHO_HUB`, humidity
  and hydrometeors from the hub scalars, at the history's `HUB_HEIGHT`
  levels (a height it does not carry is refused). The 3-D path is
  unchanged and wins when both are present.
- `woof energy hindcast plan --leaf-output-preset windfarm|energy|full`
  (default `windfarm`, with `hub_heights_m` set to the cluster sites'
  heights) sets every leaf's `[output]` on `wrf-nests` and `wrf-tiles`,
  and records it in the job. `woof energy estimate --store-preset
  windfarm [--hub-heights N]` prices the store from the preset's own
  field list (the worldwide example: about 72 TB, against 0.63 PB for
  `energy` and 2.0 PB for `full`). `woof energy hindcast optimize` now
  prices `--store-preset windfarm` by default, the leaves the hindcast
  writes, and its recipe carries the preset to the estimate step. A
  re-plan that would switch the leaf preset under segments already
  written is refused.

- `woof energy plan --topology wrf-tiles|wrf-nests --source auto` picks
  the boundary source for the sites and the `--start` cycle from
  `--source-priority` (default
  `hrrr-native,hrrr,rap,met-office-global,ecmwf-open-data,gfs,era5`):
  the first that covers the sites' box plus the planner's margin, holds
  the cycle (archive start, retention, publication era), reaches
  `--hours` and the 5000 Pa model top. The choice and every passed-over
  candidate's reasons are recorded in `plan.json` and
  `source-choice.json` (`woof-energy.source-choice.v1`).
  `woof.energy.source_select.select_source` is the same choice as a
  function, read from the registry and route table with no network
  (docs/energy-hindcast/source-select.md).
- `woof energy partition` cuts a worldwide `woof-energy.sites.v1` set
  into independent regional clusters (`woof-energy.partition.v1`):
  great-circle single linkage (default 30 km, grid-hashed, about 3 s for
  400 000 sites), bisection of clusters over `--max-extent-km`/
  `--max-sites` or the card, stable hash ids, antimeridian-safe boxes,
  a suggested parent chain, projection, topology and tile estimate per
  cluster, sized for `--card`/`--vram-gib`/`--hardware-json` without a
  local GPU probe. `woof energy plan-cluster` plans one cluster with its
  own parent. The wrf-tiles parent region now spans the sites' shortest
  longitude arc, so a site set across the antimeridian is planned
  rather than refused. See `docs/energy-hindcast/partition.md`.
- `woof energy import` reads four more wind-farm sources: the U.S. Wind
  Turbine Database (`--format uswtdb`, CSV or API JSON), Global Energy
  Monitor's Global Wind Power Tracker (`--format gem`, `.xlsx` or CSV),
  EMODnet offshore wind farms (`--format emodnet`) and OpenStreetMap
  `.osm.pbf` extracts (`--format osm-pbf`, which needs pyosmium and is
  refused without it). These formats keep operating farms only unless
  `--status` asks for more. `woof energy inventory merge` folds several
  assets documents into one wind inventory. It matches turbines by
  distance and plants by distance, name and capacity. A plant whose
  turbines are mapped gives way to those turbines. Each asset records
  its sources and licences in `woof:provenance` and `woof:licenses`. The
  output is still `woof-energy.assets.v1`. `woof energy inventory
  download` fetches USWTDB and EMODnet. See
  `docs/energy-hindcast/inventory.md`.
- `woof energy queue init|push|status|requeue` keeps energy hindcast
  jobs in an object-store work queue (`file://`, `s3://` with
  conditional writes, `gs://` with generation preconditions), and
  `woof energy worker` drains it with one loop per GPU on any number of
  nodes: leases with heartbeat renewal and expiry, bounded retries with
  backoff, a dead-letter state, exactly-once completion markers, runner
  logs uploaded per attempt, and SIGTERM releasing the lease uncharged
  for spot and preemptible machines.  See
  `docs/energy-hindcast/queue-worker.md`.
- `woof energy deploy render --backend aws-batch|gcp-batch|k8s|slurm`
  writes the files that start a fleet of `woof energy worker` queue
  workers: an AWS Batch compute environment, job queue, GPU job
  definition and array job; a GCP Batch job; a Kubernetes Indexed Job
  with workload identity; or a Slurm sbatch array. It renders
  deterministically from a typed TOML/JSON configuration and records
  the result in `deploy.json` (`woof-energy.deploy.v1`). No credentials
  are written, and a secret-looking `env` entry is refused. Missing
  account identifiers become `REPLACE_ME_` placeholders, which
  `submit.sh` refuses to run with and `--strict` refuses to render.
  `deploy/Dockerfile` (CUDA 12, or CUDA 13 with `--build-arg CUDA=13`)
  builds the locked pixi environment, the native bridges and the tables
  into a non-root image with a `woof doctor` healthcheck. Its entrypoint
  copies WPS_GEOG and the high-resolution cache from `WOOF_GEOG_URL` and
  `WOOF_HIGHRES_CACHE_URL` onto local scratch. The guide is
  `docs/energy-hindcast/deploy.md`.
- Energy hindcast jobs can write into one shared Icechunk repository on
  S3, GCS (`s3://`, `gs://`, `file://`, `memory://`) or a shared
  filesystem, many nodes at once. Credentials come from the environment,
  a role or workload identity. `woof energy icechunk init` allocates a
  year-long `(time, site, height)` site store once, and `woof energy
  extract --format icechunk --icechunk-mode region` writes one job's
  times and sites into it. `tools/wrfout_to_netcdf.py --icechunk-group
  --time-axis` writes one segment's wrfout frames for one domain onto a
  shared time axis. Conflicting commits are rebased or re-applied with
  bounded, jittered retries, so no write is lost, and re-runs are
  idempotent. `woof energy icechunk verify` reports the snapshot and how
  much of the axis is written. See `docs/energy-hindcast/icechunk.md`.
- `woof energy rating --products turbine-icing` estimates wind-turbine
  icing at each turbine's hub height. It reports liquid water content, the
  droplet median volume diameter (from Thompson `QNCLOUD`, or a documented
  default droplet number) and meteorological icing. It accretes ice
  (Makkonen, with Finstad collision efficiency) on the ISO 12494 reference
  collector, which gives instrumental icing and the ISO class, and on a
  rotating-blade proxy, which gives rotor icing. It also reports the IEA
  Wind Task 19 ice class and an uncalibrated production-loss estimate.
  `woof.energy.icing_turbine.turbine_icing_dataset` runs the same model on
  wrfout or Icechunk grids (xarray in and out, dask- and CuPy-capable,
  chunked hindcasts continue exactly). `forecast.v1` gains
  `cloud_number_mixing_ratio`, sampled from `QNCLOUD`. See
  `docs/energy-hindcast/icing.md`.
- `woof energy rating --products wind-resource,ramps` adds wind-farm
  products. `wind-resource` gives the IEC 61400-12-1:2017 rotor-equivalent
  wind speed, the power-law shear exponent, veer across the rotor,
  turbulence intensity, density-corrected generic-curve power and capacity
  factor. `ramps` finds ramp events in the power at any time step, from
  15-minute down to 1-minute output, by two definitions: a change over a
  window (15 min, 1 h and 4 h by default) and swinging-door segmentation.
  It writes per-timestep ramp flags and rates and a validated event table
  (`woof.energy.contracts.load_ramp_events`). `--power-curve` chooses
  between new generic IEC class I, class III and offshore curves and the
  existing class II curve. The same calculations are available as NumPy
  and xarray functions in `woof.energy.ramps`. See
  `docs/energy-hindcast/ramps.md`.
- `woof energy power FORECAST.nc --assets ASSETS.geojson -o power.nc`
  estimates wind farm power from turbine-specific curves. Each turbine is
  matched to a curve by make and model (exact, then fuzzy), else by rating
  and rotor diameter, else a generic class curve, and the match is
  recorded (`--matches`). It uses the rotor-equivalent wind where the
  forecast heights span the rotor, the IEC density correction, high-wind
  shutdown with hysteresis (optionally on gusts), Jensen or Bastankhah
  wakes from the turbine layout (a fallback table for plants known only by
  capacity), and availability, icing and electrical losses. Output is
  `woof-energy.power.v1`: power, gross power, wake loss and capacity factor
  per plant, with optional per-turbine series. The turbine library
  (`woof/data/energy/turbine_library.json`, about 200 machines) derives from
  the Open Energy Platform Wind Turbine Library (ODbL-1.0, (c) Reiner
  Lemoine Institut) and is rebuilt by `tools/build_turbine_library.py`. See
  `docs/energy-hindcast/power.md`.
- Hub-height wind inside the model. `[output] hub_wind = true` or
  `hub_heights_m = [...]` writes `WSPD_HUB` and `WDIR_HUB` (wind speed and
  earth-relative direction at each configured height above ground,
  default 40 to 200 m) on a new `hub_height` axis. It also writes
  `WSPD_HUB_MAX`, `WSPD_HUB_MIN` and the time-weighted `WSPD_HUB_MEAN`,
  computed from every model step since the previous history frame, so a
  ramp inside a 15-minute file is recorded. `HUB_WINDOW_S` gives how many
  seconds those statistics cover. `hub_sites` with `hub_sample_interval_s`
  writes a time × site × height sidecar,
  `hubwind_d0N_<time>.nc`, for each history frame. The diagnostic
  changes no model value and is not saved in checkpoints. After a resume
  the statistics start again from the restart time, and `HUB_WINDOW_S`
  shows that. Streamed (`[tiles]`) domains, ensemble capture and nest
  relocation are refused by name. See docs/energy-hindcast/hub-wind.md.
- `woof energy estimate` prices a wind-farm hindcast before any GPU is
  rented. It reads a `wrf-tiles`/`wrf-nests` plan, a partition document, or
  summary statistics (`--clusters N --footprint-km2 A`) and reports
  GPU-hours, instance-hours, wall clock for `--instances` (or the instances
  a `--deadline-days` needs), on-demand and spot dollars per cloud instance,
  and the Icechunk store's size and monthly cost. The output is a
  `woof-energy.cost-estimate.v1` JSON on stdout and a table on stderr.
  Throughput is calibrated on two consumer-card timing receipts and scaled
  by memory bandwidth, so every figure carries a 0.5x-1.5x band. Prices
  come from a dated, editable `woof/data/energy/cloud_prices.json`
  (as of 2025-07-01) and are never fetched live.
  See docs/energy-hindcast/cost.md, including a worked estimate for every
  public wind farm worldwide at 200 m for one year.
- `--card` accepts cloud datacentre parts: `h100-80gb`/`h100-sxm`/
  `h100-pcie`, `h200`, `a100-80gb`, `a100-40gb`, `l40s`, `l4` and `a10g`.
  Each part sizes against the capacity it reports rather than its marketing
  size (an L40S at 45.0 GiB). These rows live in the new `woof.card_catalog`
  with SM count and bandwidth and are marked declared, not measured locally.
- `nwp_diagnostics = 1` now also writes the wind members of WRF's
  `nwp_diagnostics` family, `WSPD10MAX`, `W_UP_MAX` and `W_DN_MAX`, plus
  `U10MAX`/`V10MAX` (the 10 m wind at the instant of the speed maximum)
  and `GUST`, the interval-maximum surface gust from the NCEP UPP
  `CALGUST` method. Each is folded on every model step on the GPU, reset
  after each history frame and carried in checkpoints. The `energy`
  preset selects them. The method and where WOOF differs from WRF are in
  `docs/energy-hindcast/gusts.md`.

- Station verification reads Dynamical.org's ASOS Parquet archive of
  the Iowa Environmental Mesonet's reports: the United States and 14
  other countries, about 4,060 stations in 2026. `woof verify-visuals
  --station-source {auto,dynamical,iem}` or `WOOF_VERIFY_STATION_SOURCE`
  selects the route; `auto`, the default, takes Dynamical.org where its
  frozen station table has stations in the domain and the IEM's
  `rw_asos` elsewhere or when the read fails. Only the needed row groups
  and columns are fetched, by HTTP range requests, and cached under
  `~/.woof/cache/dynamical-asos/` (`WOOF_DYNAMICAL_ASOS_CACHE`). Both
  routes write the same station and surface files, so `rw_verify` scores
  2 m temperature, dewpoint and 10 m wind unchanged; precipitation is not
  read. `verification.json` and each hour's receipt name the source,
  any fallback reason and the data attribution. The archive is labelled
  experimental and states no licence. `pip install 'recast-woof[obs]'`
  adds `pyarrow`, which the Pixi environment carries.
- `woof obs dynamical-asos --bbox W,S,E,N --valid-time ISO --out DIR`
  writes those files for any box and hour, and `woof doctor` reports the
  route in a non-blocking row. The obs battery reads the archive through
  `DynamicalAsosSurfaceSource`.
  Coverage and limits are in `docs/international-obs.md`.
- `woof energy` produces high-resolution forecasts (typically 100 m or
  50 m) along power lines, substations, wind farms and solar farms.
  `woof energy fetch` reads OpenStreetMap power infrastructure through
  the Overpass API (ODbL 1.0; the attribution travels in each assets
  file), cached under `~/.woof/cache/energy-osm/`
  (`WOOF_ENERGY_OSM_CACHE`). `woof energy import` reads PyPSA-Eur
  network CSVs, the UK REPD, GeoJSON and CSV. `woof energy sites`
  samples lines every `--spacing-m` with the conductor bearing and adds
  substations, turbines at hub height and PV farms. `woof energy run`
  runs a plan, `woof energy extract` samples it at the sites, and
  `woof energy rating` computes IEEE 738 line ratings, Makkonen
  conductor icing, wind power and PV power. Four versioned files
  (`woof-energy.assets.v1`, `sites.v1`, `plan.v1` and `forecast.v1`)
  connect the stages.
- `woof energy plan` has three topologies. `wrf-nests` is one run with
  up to 20 sibling nests. `wrf-tiles` is one regional parent run plus
  any number of offline `woof downscale` tiles along the corridors: an
  irregular WRF topology for long lines and national grids. `hex-swath`
  is an MPAS mesh refined along the corridors, subject to the mesh
  generation gates.
- The `energy` history preset (`[output] preset = "energy"`) keeps the
  fields the extractor reads, including direct normal and diffuse
  shortwave irradiance (`SWDDNI`, `SWDDIF`) for the forecast's `dni` and
  `dhi`.
- The Rust site sampler (`librw_sitesample.so`, override with
  `WOOF_SITESAMPLE_BRIDGE`) interpolates wrfout history to sites and
  heights above ground. It interpolates bilinearly on mass points and
  linearly in height, and it never extrapolates.
- `woof doctor` reports `woof energy` in a non-blocking row: whether the
  package imports, the Overpass cache size, whether the site sampler is
  on disk, and whether the optional `xarray`, `zarr` and `icechunk`
  packages import. It contacts no host. The guide is
  `docs/energy-forecasts.md`.
- The hex (MPAS) model reaches 100 m and 50 m cells. An opt-in
  experimental timestep lane (`woof hex forecast --experimental-dt`,
  `WOOF_HEX_EXPERIMENTAL_DT=1`) admits whole-millisecond timesteps below
  the 5 s anchors, 0.5 s at 100 m and 0.25 s at 50 m, when Courant,
  radiation divisibility and binary64 clock closure hold. Every receipt
  and history file is stamped `experimental-unanchored`, and the anchor
  table is unchanged. Below the anchors the CUDA path recovers theta
  increments with compensated summation.
- The MPAS v8.4.1 LES closure is ported: `woof hex forecast --les-model
  {off,3d_smagorinsky,prognostic_tke}` with `--pbl off`. The column takes
  its level count from the vertical file, up to 256 levels, and the `les`
  vertical preset puts fine layers near the ground.
- Adaptive meshing: `woof hex density` writes `woof-hex.density.v1`
  spacing rasters from sites, assets, terrain or forecast fields, and
  `woof mesh --density-raster` generates from them. `woof mesh
  --regional-window` relaxes only inside a window, and generated meshes
  default to incremental triangulation. `woof hex remap` moves a state
  between meshes conservatively, and `woof hex adapt` turns forecast
  history into the next cycle's density raster.
- New hex doors: `woof hex register`, `woof hex vertical`, `woof hex
  static-highres` (GLO-30 terrain and CGLC land use), `woof hex
  intermediate --source {gfs,gdas,ecmwf-open-data,era5,aifs}` through the
  Rust `met_intermediate`, and `--source wrfout` to force a hex limited
  area from a WOOF WRF run. Hex history gains `SWDDNI`, `SWDDIF`,
  `COSZEN`, `zgrid` and `xtime`, and output-variable selection.
- `woof energy plan --topology hex-swath --hex-experimental-dt` emits the
  full hex command chain, and `wrf-tiles` tiles now carry the LES physics
  and the `energy` output preset through `woof downscale --child-config`.
- `components/hex/tools/mint_dt_anchor.py --regional-plan` plans a
  sub-second timestep mint on a limited-area cull without running it.
- Every physics scheme in the regional, hex (MPAS) and global models runs
  up to `nz = 256` vertical levels, which is also the acoustic solver's
  ceiling. Before, WSM6 and WDM6 stopped at 80 levels; Kain-Fritsch, YSU,
  Shin-Hong, MYJ, MYJ-urban and SASE at 128; and both longwave radiation
  arms at 128 layers, which is 115 levels at `p_top = 5000` Pa. Radiation
  now sizes its column for each run as `nz` plus the cap layers above the
  model top, so `p_top` no longer lowers the ceiling. WSM6, WDM6 and MYJ
  keep their columns in global workspaces. Device sizing prices each
  per-thread frame that grows with `nz` per level. Those frames were
  re-measured on sm_86 only. `woof check` refuses a deeper column and names
  the scheme. No full-physics real-data run above 192 levels has been
  integrated yet.
- The hex model's level ceiling now comes from the physics a run selects:
  the smallest bound of its schemes in `woof/physics_vertical_contract.py`,
  capped at the hex column's own 256. Before, it was a copy of WSM6's 80,
  which also refused P3 and aerosol-aware Thompson columns that those
  schemes can run. `woof hex forecast`, the mesh bind, `woof energy plan
  --nz` and the dt-mint plan use it. The forecast driver checks again with
  the run's own microphysics and model-top pressure before it seals the
  physics seam. The YSU gravity-wave-drag kernel compiles for the run's
  column up to 256 levels (was 160). Device admission prices it at 44 B
  per level: 11,392 B per thread at 256 levels. The `les` preset still
  defaults to 80 levels. Timestep anchors and regional classes are still
  measured at 55 levels only.
- `woof energy hindcast plan|status|materialize|run-local` runs a long
  reanalysis as a chain of cold-started segments. Each cluster and date
  range becomes daily `woof-energy.hindcast-job.v1` jobs: a 30 h run with
  6 h of spin-up, keeping 24 h. Lengths and cycle hour are configurable,
  and the job ids are deterministic. Every job records the boundary
  source chosen for its segment and whether it changed from the previous
  segment. On `wrf-nests`, `history_begin_s` is set on every domain and
  leaves write every 900 s (or finer, such as 300 s). Each job carries
  Icechunk targets and a cost hook. A `woof-energy.hindcast-manifest.v1`
  manifest tracks status and resume. See
  `docs/energy-hindcast/driver.md`.
- `woof domain` takes an explicit model column: `--p-top-pa`,
  `--eta-levels` (a comma list or a file) and `--dzbot`, `--dzstretch-s`,
  `--dzstretch-u` and `--max-dz` (WRF 4.6.1 `compute_eta` level
  generation). The column is written as explicit `eta_levels` and
  `p_top`. It must run strictly from 1 down to 0 with at most 256 levels,
  and its top must lie inside the source's reach. `woof energy plan
  --topology wrf-nests|wrf-tiles` takes the same flags. With any of them
  set, the planner builds the wind-energy column
  (`woof.energy.vertical`). Its defaults are a 5500 Pa top (19.97 km),
  70 levels and a 12 m lowest layer. It refuses a model top above 20 km
  in the standard atmosphere and any column with fewer than 8 layers
  below 250 m. The column record is written to `vertical.json`
  (`woof-energy.vertical.v1`). Without the flags, nothing changes. See
  `docs/energy-hindcast/vertical.md`.
- `woof energy hindcast optimize` ranks leaf spacing x levels x segment
  layout x cloud offer by estimated cost and keeps the rows that meet
  `--deadline-days` (and `--max-instances`). It re-partitions the sites
  in-process once per card memory and spacing, with the cuts cached under
  `--partition-dir`. Every row is marked an estimate with its throughput
  and utilisation band and the price table's age. The chosen row carries
  the partition, estimate and plan commands, and its cost at 0-3 h of
  spin-up. The output is `woof-energy.cost-optimize.v1`. See
  `docs/energy-hindcast/cost.md`.
- The cost model now has a documented utilisation term. Throughput is not
  linear in cells: an occupancy knee plus a fixed per-step cost, in three
  assumed pairs (optimistic, central, pessimistic). Each pair has `K`
  refitted on the receipts, and the band is the envelope over the pairs.
  Every offer reports its utilisation, so a small domain is no longer
  priced as if it filled a big card. These are assumptions to replace
  with a cells sweep on the rented card.
- The price table has AWS `g6.xlarge`/`g6.12xlarge` (L4 24 GB) and
  `g5.12xlarge`/`g5.48xlarge` (A10G) rows, with on-demand prices as of
  its 2025-07-01 date and illustrative spot prices.

Changed:

- Inputs are verified once, not on every re-run. Re-running `woof go`
  on a finished 33 GB ICON cycle spent about 66 minutes in the fetch
  stage re-hashing files it had already proven. The forecast preflight
  and the post-run check then read the prepared inputs again.
  - After a full read proves a file's or prepared-cache array's SHA-256,
    woof keeps a digest stamp of the file's device, inode, size, mtime and
    ctime in a per-user cache (`~/.cache/woof/verify-stamps`;
    `WOOF_VERIFY_STAMPS` moves it, or `off` disables it). A later check of
    a stat-identical file reuses the digest without reading it. Any
    differing field, or a missing or corrupt stamp, means a full read, and
    a file changed less than 2 s before its read is never stamped. This
    applies to `woof fetch`'s already-present check, `woof go`'s
    reused-preparation check, and the forecast preflight.
  - The post-run "inputs changed during execution" check is now a stat
    comparison against the preflight's reads. A rewrite always moves
    ctime, so a rewritten input is still refused. A change that keeps
    every stat field is not seen; `WOOF_VERIFY=full` or
    `--verify-inputs full` on `woof fetch`/`woof go` reads every byte at
    every check, as before. `full` is the default on Windows, where
    `st_ctime` is the creation time. An unknown `WOOF_VERIFY` is refused
    before anything is fetched or read.
  - Receipts say which way each input was proven. Fetch manifests have a
    `verification` block and a per-file `verified` (`hashed`, `memo` or
    `stamp`), `report.json` has `input_verification.preflight`/`post_run`,
    and a reused preparation's decision has `verification`.
  - Full reads are faster too. Files and arrays are read 8 at a time
    (`WOOF_VERIFY_WORKERS`) in 16 MiB blocks; prepared arrays are hashed
    without loading them into memory. A table-route fetch (ICON, the DWD
    tree) now asks once whether the request is already on disk. Before,
    it asked up to three times, re-reading every file each time. See
    DATA.md and PIPELINE-STAGES.md.
- Hindcast defaults are now the cost-efficient end of the requirement.
  On the US + EU-offshore partition (AWS spot, central) they bring the
  year from about $439k (200 m, 70 levels, 8 h runs with 2 h spin-up, on
  g5.xlarge) to about $133k:
  - `woof energy partition --leaf-dx-m` and the hindcast leaf spacing
    default to 300 m, not 200 m and 100 m. 100-250 m is on request.
  - `woof energy hindcast plan --nz` defaults to 49
    (`woof.energy.vertical.HINDCAST_NZ`). That is the smallest wind-energy
    column with at least 8 layers below 250 m, a 12 m lowest layer, a top
    at most 20 km and no layer deeper than 1000 m, and it keeps the
    70-level preset's 10 rotor layers at about 0.76x the cost.
  - Segments are 9 h runs from each 00/06/12/18 UTC init with 3 h of
    spin-up, keeping `[init + 3 h, init + 9 h)`. They were 6 h runs with
    no spin-up. `--segment-hours 6 --spinup-hours 0` restores the old
    layout at about 0.68x the cost. `--segment-hours 6` alone is refused
    rather than read as 3 h windows off the 6-hourly cycle.
- `woof energy estimate` defaults follow the driver: 9 h segments with
  3 h spin-up, 300 m leaves and 49 levels. Without `--segments`, the
  count stores one year (`ceil(8760 / kept hours)`, 1,460 by default).
  The old defaults were 365 x 30 h with 6 h spin-up, 200 m and 60 levels.

Fixed:

- **Strict mode with no mixing package now adds its held dry tendencies.**
  With `GPUWM_WRF_EXACT=1`, the stage-1 lateral relaxation of a specified
  or nested domain and the physics tendencies are folded into the held
  `*_tendf` slots, as WRF's `rk_addtend_dry` does. When no mixing package,
  diff6 or observation nudging ran, `add_fixed_dry_tendencies` returned
  early, so both were dropped:
  - The relaxation zone had no u, v, theta (or w) relaxation.
  - The physics never reached u, v, theta or the moist scalars.
  The held slots are now added whenever strict mode has folded something
  into them. They are zeroed every step. The default (fast) path was not
  affected, because it applies the relaxation and physics on their own.
- **Adaptive-step runs with a cumulus scheme change answers.** On an
  adaptive clock, convective rain and the Kain-Fritsch hold stopped
  following WRF. WRF's `advance_ppt` (`RAINC += PRATEC*DT`, the KF `NCA`
  expiry, `NCA -= DT`) runs on every model step. woof ran it only when the
  step ended on a multiple of `clock_dt`, a test meant for the
  compatibility integrator's internal substeps. Without substeps that is
  the live `dt`, which an adaptive clock's elapsed time almost never
  divides. So `RAINC` missed nearly every step, and a triggered KF column
  held its heating far past its convective time scale and never
  retriggered. The previous-KF Rust planner (`cu_physics = 99`) had the
  same test.
  - Every scheme on the held-`PRATEC` path was affected: KF, the previous
    KF, MSKF, KF-CuP, BMJ, Grell-Freitas, Grell-Devenyi, the SAS family
    and CAM ZM.
  - This includes the wizard's default `--clock auto` emissions outside
    the tropics that carry Kain-Fritsch, and `--clock tropical-adaptive`.
    Fixed-step runs are unchanged, byte for byte (Manila 12 km fixed
    clock: all 25 history files identical).
  - Measured on Manila 12 km (Kain-Fritsch, GFS 2026-11-07 00Z, 24 h),
    the tropical opt-in's domain-mean rain went from 2.05 mm (−59%
    against the fixed clock's 4.99 mm) to 5.89 mm (+18%). A fixed 60 s
    step gives 5.68 mm (+14%).
  - `tests/test_kf_adaptive_wrf471_oracle.py` grades the driver against
    WRF v4.7.1 KF over 110 varying steps (`tools/kf_adaptive_wrf471_oracle`).
    The strict build matches NCA, RAINC, PRATEC and RAINCV word for word
    on CUDA and Metal.
  - WRF sets `cudt = 0` for BMJ under an adaptive step, as it does for
    KSAS. A BMJ config with an adaptive step and `cudt_minutes > 0` is now
    refused, and `woof import-namelist` rewrites it to 0.

- A fine nest over steep ground could go non-finite within seconds. A
  100 m nest whose 30 m Copernicus terrain read a 1.56 slope (57 degrees)
  on a canyon wall went non-finite at its fourth step, two model seconds
  in. Halving its step, six acoustic substeps, `epssm` 0.9 and `diff_opt`
  1 did not help; smoothing the ground did. High-resolution terrain
  (`[static.highres]`, the default at 1 km and finer) now gets a
  steep-ground pass at preparation: ground steeper than 0.85, the
  steepest slope any measured acoustic substep count holds, is smoothed
  down to it by local 1-2-1 rounds, and only that ground. Other ground
  keeps its exact bytes, so flat and gentle domains are unchanged, and
  the run clock is untouched. The pass reaches at most 2.5 km and runs at
  500 m and finer (where its rounds leave ground still steeper, the
  preparation says so); the terrain window is read that much wider so a
  moving nest's corridor crop still equals its footprint. The static
  receipt records what moved under `steep_ground`. Re-prepare to pick it
  up; no configuration change is needed. Since the 1.1.0 merge this pass
  is off: 1.1.0's terrain auto-smoothing smooths every route's terrain to
  the run's measured slope limit and records it as `terrain_autosmooth`.
- Nested stability recovery never saw the most common blow-up. The
  per-step gate raised a plain `RuntimeError` for a non-finite state, so
  recovery only caught the every-fourth-step full-state validator and
  `stability-recovery.json` read `attempts: []`, `failures: []` and
  `FAILED` with no reason. The gate now raises
  `woof.core.lagged_health.StepStabilityError` (still a `RuntimeError`,
  same message). Recovery records it and either retries or says why it
  cannot under `refusal`: a moving or fixed-clock tree, or one with no
  checkpoint yet.
- A long moving-nest run could run out of GPU memory at a move. An
  asynchronous checkpoint kept references to the live state arrays it had
  already copied to host until it was published, so a nest move or a
  containment slide while a checkpoint was being written could not free
  the outgoing domain, and its rebuild put a second copy of that domain on
  the card. With a 256-level 240 x 240 / 324 x 324 nest pair that is about
  7 GB, and it outlasted the forecast's priced envelope on a 48 GB card.
  Measured at 64 levels: +691 MiB at a slide and +1,075 MiB at a move at
  every checkpoint boundary before the fix, nothing after it. The
  checkpoint now keeps only paths and sizes once its snapshot is queued.
  Before a relocation releases a domain, the in-flight snapshot and any
  queued `direct`-mode history frame drop their device references, and the
  domain's named scratch slots are released with the rest of its arrays.
  No output byte changes.
- A moving nest with a `[relocation.containment]` parent could die mid-run
  at a containment slide. The runner clamped the slide to
  `[relocation.containment] max_move_parent_cells`, then judged it against
  the mover's own `[relocation] max_move_parent_cells`, so any slide wider
  than the mover's cap refused with "the move is N parent cells, over the
  configured maximum". This hit `woof relocation from-track` itineraries,
  whose containment cap is wider than their row cap. A slide is now judged
  against the containment's cap.
- `woof go` refused a sealed mapped single-domain preparation (for example
  `icon-global-ml`) at the forecast stage, calling it "a multi-domain
  hierarchy product", because its proof records no top-level
  `input_manifest_sha256`. It now binds the evidence manifest, the one
  `woof sim` binds.
- `woof energy estimate --partition` silently ignored `--leaf-dx-m`, and a
  job's spacing, when the partition's clusters carried their own
  `leaf_dx_m`. A spacing that disagrees is now refused, and the refusal
  says to re-partition (`woof energy partition --leaf-dx-m`, or `woof
  energy hindcast optimize`, which re-cuts per spacing).

- `woof energy hindcast run-local --force` on a job the manifest called
  complete marked it `running` and then returned "skipped", leaving it
  stuck; a forced run now runs.
- `woof energy hindcast materialize` of a partition cluster handed
  `woof.energy.partition.plan_cluster` a `sites_path` it passed on to the
  planner (a second one on wrf-nests, an unknown one on wrf-tiles), so
  every partition job was refused with a TypeError; `plan_cluster` binds
  its own sites file.
- `woof go CONFIG --prepare-only` now stops once the prepared bundle is
  sealed on every prepared route, prints `{"status": "PREPARED",
  "prepared_root": ...}` and exits 0. Before, a config on the staged
  route (ICON, IFS and the other `woof prep` sources) or the native HRRR
  route was sent to the full run plan: it printed `fetch -> prepare ->
  forecast`, prepared, sealed and then ran the whole forecast. The run
  plan now carries the stop as `run_options.prepare_only`, so the launch
  keeps its gates, `launch.log`, events and shared download cache. The
  plan line reads `fetch -> prepare`, and `--dry-run` with it lists only
  those stages. `--prepare-only` with `[case_data]`, `--prepared-root`,
  `--restart`, `--wps-namelist` or `--restart-roster` is refused, since
  those inputs already exist. Under `--prepare-only` the forecast memory
  gate warns instead of refusing and the forecast-device check is
  skipped, since no forecast starts.
- `[case_data]` with only the GFS policy keys (`gfs_lake_skin`,
  `gfs_lake_ice`, `gfs_snow_convention`) now stays on `woof go`'s fetch
  route, and the downloaded GFS preparation reads them. Before, any
  `[case_data]` table sent `woof go` to the declared-inputs route, where
  `--prepare-only` refused it and the native forcing had to be GRIB1, so
  the lake policies could not reach a downloaded GFS run. A table with any
  other key routes, and is refused, as before; configs without the table
  are unchanged.
- `woof ducting PATH... --out DIR [--max-height M] [--region FILE.geojson]
  [--sea-only] [--glob PATTERN]` diagnoses radar ducting from `wrfout`
  frames: modified refractivity, surface-based and elevated duct base, top
  and strength per column, and a CSV of coverage over a region. Evaporation
  ducts are below the model's lowest levels and are not diagnosed.
