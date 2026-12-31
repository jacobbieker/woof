# Every option, every door

The complete command-line surface, read off the parsers themselves.  It exists because a flag that appears in no document is a feature nobody can reach: `--parent-namelist` gated the whole stock-WRF-parent route, `--tiles` gated the only streamed prepared route, and neither was written down anywhere.

`tests/test_docs_extras_agree_with_code.py` holds this page against the parsers in both directions, so it cannot fall behind the code and cannot name a flag that was removed.  Regenerate it with `python -m tools.build_cli_options_doc` after changing any option.

Visible options use the help text the tool itself prints.  A door's positional arguments come first, in the order they are written on the command line and under the names its `--help` usage line gives them: `[NAME]` is optional, `NAME [NAME ...]` repeats.  Where an argument is restricted to a fixed set of values, run that door with `--help` for the list -- it is read from the tree at run time rather than pinned here.  `--help` itself is omitted.

Some options have another name on another command.  Each command also takes the other names of its own option: `--point`, `--center`; `--outdir`, `--out`, `--output`, `--output-dir`, `--out-dir`; `--spacing-km`, `--root-dx`; `--devices`, `--device`; `--dry-run`, `--dry`.  A mistyped option is answered with the nearest ones the command has.  `woof --help-all` lists the commands by what they are for, and `woof dev --help` the tools for working on WOOF-ArWen itself.

## `rw-wps`

`--validate-physics-plan`, `--canonical-physics-plan-output`, `--extend-root-preparation`, `--sealed-prepared-cache`, `--domain-source-orography`, `--validate-hrrr-domain` and `--no-stock-wrf-export` are gates on the preprocessing route; each is off unless named.

| option | what it does |
|---|---|
| `--accept-licence LICENCE` | explicitly accept a model row's exact restricted/unresolved weight licence; repeat for multiple licences |
| `--ack` | registry-owned expert physics acknowledgement id; repeatable |
| `--as-posted POSTING_DIR` | prepare as an as-posted fetch publishes the window's leads: POSTING_DIR is that fetch's posting/ folder; the preparation starts on the first leads and its seal writes the input manifest, so no --source-manifest pair is given (a mapped source names where with --author-input-manifest, beside the fetched files) |
| `--author-input-manifest` | create an exact mapped or 20CRv3 input manifest; conflicts with an existing --source-manifest/--source-manifest-sha256 pair |
| `--author-mapping` | create-only path for a mapping compiled from --descriptor; the adjacent *.authoring.json receipt binds descriptor/Vtable bytes |
| `--author-only` | author the requested create-only mapped contract or 20CRv3 member manifest and exit; requires --author-input-manifest and does not need run geometry |
| `--bridge` | prebuilt woof all-Rust source-specific GRIB bridge executable; omitted on the era5/gfs routes it resolves through the shared bridge ladder (environment override, a checkout build, staged bridges under ~/.woof/bridges) exactly as woof go does |
| `--canonical-physics-plan-output PATH` | create an exact canonical UTF-8 copy of the plan validated by --validate-physics-plan; refuses an existing output |
| `--child-workers` | bounded CPU worker budget for parallel d02..dNN initialization (1..32) |
| `--composition` | strict gpuwm-mapped-composition-v2 product join contract |
| `--contributing-mapping ROLE=PATH` | cross-source composition: a contributing source's own mapping document under the mapping_role its field_sources binding declares; bytes must hash to the composition's pinned SHA-256 |
| `--cpu-preprocess-bridge` | with --preprocess-backend cpu, the preprocessing library the CPU backend loads (default: the one the resolution ladder picks; WOOF_CPU_PREPROCESS_BRIDGE sets it for every backend) |
| `--cycle` | GFS cycle, YYYY-MM-DDTHH or YYYY-MM-DD_HH:MM:SS |
| `--descriptor` | explicit rw-wps.descriptor.v1 science contract; requires --author-mapping and, for GRIB, --vtable |
| `--domain-source-orography DNN=PATH` | ERA5 hierarchy source-orography binding; repeat once for every domain (d01..dNN). All bindings use --source-orography-variable |
| `--domain-spec` | strict gpuwm-hrrr-target-domain-v1 Lambert root-domain JSON; nested layouts come from --wps-namelist/--namelist-input |
| `--dry-run` | validate route-specific arguments and print the exact internal command |
| `--experiment-config` | the experiment TOML being prepared; its run length stands in for --run-seconds |
| `--experiment-config-suite` | bind the explicitly configured physics suite in the native export |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--extend-root-preparation` | sealed HRRR predecessor to extend by exactly one forcing hour |
| `--forecast-end-hour` | inclusive absolute HRRR source lead |
| `--forecast-start-hour` | absolute cycle-relative HRRR lead used for model time zero |
| `--geog-root` | WPS_GEOG root used to build a domain-specific native static cache; requires --domain-spec and replaces --static-cache/--static-receipt |
| `--gfs-series` | tab-separated HOUR and GFS GRIB2 path inventory |
| `--grib` | combined ERA5 GRIB1 series |
| `--grib2-dump` | override the GRIB2 dump tool; omitted, it resolves through the shared bridge ladder exactly as --grib2-inventory does |
| `--grib2-inventory` | override the GRIB2 inventory tool; omitted, it resolves through the shared bridge ladder (WOOF_GRIB2_INVENTORY, a checkout build, the wheel's bundled copy, then the staged ~/.woof/bridges) |
| `--hierarchy-workers` | bounded mapped d02..dNN initialization workers (1..32) |
| `--history-interval-seconds` | positive output cadence used by HRRR preparation and the prepared-cache forecast identity |
| `--initial-inputs JSON` | separate packaged analysis inventory for the initial state; --source continues to supply every lateral boundary frame |
| `--input` | mapped source file; repeat in deterministic time/file order |
| `--input-list` | file naming the mapped source files, one path per line, in the same deterministic time/file order the repeated --input flag spells; the spelling that keeps a field-per-file source's hundreds of inputs inside the Windows 32 KB command-line limit |
| `--list-sources` | print the provenance-bound source capability manifest as JSON |
| `--mapped-engine {rust,python}` | which engine decodes mapped source bytes; omitted, the default engine runs. `python` is a documented WORKAROUND -- the slower Python decode path, kept reachable so a decode the Rust engine gets wrong has a way around it while the defect is fixed -- not a supported mode to prefer |
| `--mapping` | strict rw-wps.mapping.v1 field/coordinate/target contract |
| `--member-anomaly JSON` | EXPERIMENTAL: a roster member's gpuwm.member-anomaly.v1 declaration, added to the mapped state at the times it names before real initialization |
| `--namelist-input` | the run's WRF namelist.input (required on the HRRR route); nested layouts come from it and --wps-namelist |
| `--namelist-support-report` | classify --wps-namelist/--namelist-input and print the exact stock-WRF versus woof support report as JSON |
| `--no-stock-wrf-export` | prepare the forecast only, and do not attempt the bonus unchanged-WRF wrfinput/wrfbdy export |
| `--output-root` | folder the prepared tree is written to |
| `--physical-base-prepared` | HRRR base preparation whose sealed bridge can be reused |
| `--physical-input-provider` | posted native physical provider with a frozen member plan |
| `--physical-input-store` | sealed native physical snapshots on the target grid |
| `--physical-member-index` | original recipe member index in the posted provider |
| `--physical-output-store` | capture native mapped snapshots before real initialization |
| `--physics-profile` | optional assertion that the experiment IS this shipped single-domain suite, refused on any switch drift; omitted, the config's own physics is prepared as written and its WRF-verification status is reported (the HRRR route still requires a shipped profile: its cold-start evidence contract is profile-keyed) |
| `--pipeline-workers` | HRRR route: decode workers, 1 to 64 (default 8) |
| `--prepare-workers` | HRRR route: independent boundary-slab initializers from f01 on, 1 to 32; f00 uses the same count for its CPU column work (default 2) |
| `--preprocess-backend {cuda,cpu,auto}` | select CUDA or deterministic parallel CPU preprocessing |
| `--preprocess-backend-reason` | _(accepted, but not listed by --help)_ |
| `--preprocess-workers` | threads for CPU preprocessing (default: this machine's CPUs, at most 8, the count its host RAM estimate was measured at; a larger count peaks above that estimate); under --preprocess-backend cuda, the threads of the host steps (masked soil, snow, skin temperature and sea ice), default every CPU |
| `--provenance ROLE=PATH` | composition provenance binding |
| `--root-preparation` | sealed output of the native HRRR root-preparation command; enables parallel d01..dNN hierarchy export for max_dom 1..21; the two namelists remain the topology authority |
| `--run-seconds` | forecast length in seconds the preparation covers (default: the --experiment-config run length) |
| `--sealed-prepared-cache` | opt in to a prefix-sealed operational HRRR root preparation |
| `--show-physics-registry` | print the canonical GPUWM-owned physics registry v2 as JSON |
| `--show-source MODEL` | print one source declaration as JSON |
| `--show-support-matrix` | print the versioned native WRF compatibility matrix as JSON |
| `--source MODEL` | native source adapter id |
| `--source-format {grib1,grib2,netcdf}` | input format; must agree with the sealed rw-wps.mapping.v1 document |
| `--source-manifest, --source-sha256s` | SHA-256 file manifest covering every downloaded source file |
| `--source-manifest-sha256, --source-sha256s-sha256` | expected SHA-256 of --source-sha256s |
| `--source-orography` | the file that holds the source model's terrain height |
| `--source-orography-variable` | the variable of --source-orography that holds it (the ERA5 route's default: SOILHGT) |
| `--source-root` | the folder holding the source's files: the fetched HRRR cycle, the 20CRv3 member files --author-only reads, or, for a source whose fetch-route row declares its folder layout, the folder whose inputs and supplements it binds itself, authoring DIR/inputs.json and preparing into CONFIG-prepared beside the experiment config (CONFIG-prepared-2 and on once that exists) unless --output-root names one |
| `--source-top-pressure-pa` | smallest pressure represented by the selected source; used by --namelist-support-report to reject vertical extrapolation |
| `--static-cache` | sealed static fields to reuse instead of building them from --geog-root; give --static-receipt with it |
| `--static-input` | prepared static input to reuse instead of --geog-root; give --static-receipt with it |
| `--static-receipt` | the receipt of --static-cache or --static-input, given with it |
| `--statics-corridor GRID_IDS` | also seal child-resolution statics over the ground each child can reach (the moving-nest corridor); bare flag covers every child domain, or pass comma-separated child grid ids (e.g. 2,3). Required before the prepared tree runner will honor a [relocation] follow source |
| `--stock-wrf-export {optional,required,off}` | mapped preparation's WRF file product: optional by default, required with early configuration admission, or off |
| `--stock-wrf-namelist-input` | unchanged-stock-WRF namelist matching the native hierarchy except for the certified longwave selection and the stock-only ghg_input and do_radar_ref keys; both declare use_theta_m = 0, the dry theta the exported files hold |
| `--storm-center LAT,LON` | vitals/tracker storm center in degrees |
| `--storm-merge SOURCE` | inner-core donor source; opt-in balanced initialization |
| `--storm-merge-grid SOUTH,WEST,DEGREES,NX,NY` | initialization lattice; background is resampled before insertion |
| `--storm-merge-input FILE` | a donor source file (repeatable; required with --storm-merge): the files the donor source's ordinary fetch writes |
| `--storm-merge-into-member` | the background is one ensemble member and the donor a deterministic core: each member takes the same inner core and keeps its own environment |
| `--storm-merge-perturb-member K/N` | TC-VP1: member K of an N-member ensemble takes its own balanced perturbation of the merged core (intensity, RMW, position) drawn from the packaged table |
| `--storm-merge-perturb-row ROW` | row of woof/data/tc/vortex_perturbation.json (default: default) |
| `--storm-merge-perturb-table TABLE.json` | a vortex perturbation table other than the packaged one |
| `--storm-merge-perturb-vitals VITALS.json` | tc-vitals/1 document (rw_tc_vitals) whose record at the initial time centres the draws |
| `--storm-merge-radius-km` | radius around --storm-center inside which the donor core replaces the background whole (default 150 km) |
| `--storm-merge-supplement ROLE=FILE` | a supplementary donor file under the role its packaged composition names (repeatable) |
| `--storm-merge-width-km` | width of the ring outside that radius over which the donor blends smoothly into the background (default 150 km) |
| `--supplement ROLE=PATH` | composition supplement binding; repeat roles for multiple files |
| `--upper-source-root DIR` | a `woof fetch --source gfs` folder for the same valid times; its isobaric levels carry the column above the source's own top at the initial state and every boundary time (woof.ingest.upper_splice) |
| `--valid-time` | initial UTC time, YYYY-MM-DDTHH or WRF form YYYY-MM-DD_HH:MM:SS. On --source hrrr this is the CYCLE; model time zero is cycle + --forecast-start-hour and is derived for every stage |
| `--validate-hrrr-domain PATH` | validate a strict HRRR target domain and its complete native interpolation window |
| `--validate-physics-plan PATH` | validate and resolve a gpuwm-physics-plan-v2 JSON document |
| `--version` | show program's version number and exit |
| `--vortex-init {off,relocate,vitals-da}` | TC initial-state route; the private data-assimilation cycle owns vitals-da |
| `--vortex-inputs` | sealed canonical TC transform declaration for native GFS initialization |
| `--vortex-size-change-limit FRACTION` | largest RMW change of one relocation (default 0.15, the published per-cycle bound) |
| `--vortex-vitals VITALS.json` | tc-vitals/1 document (rw_tc_vitals) holding the record at the initial time |
| `--vtable` | ERA5 GRIB1 Vtable |
| `--wps-namelist` | standard WPS geometry/static-selection namelist |
| `--wrf-version {3,4}` | with --namelist-support-report: the WRF line the namelist was written for, which selects only the Registry default an omitted &dynamics/use_theta_m takes (3: 0, dry theta, the line operational HRRR v4 runs; 4, the default: 1, moist theta) |

## `woof`

| option | what it does |
|---|---|
| `--backend {cuda,amd}` | execution backend (default: CUDA; AMD is experimental) |
| `--help-all` | show every command |

## `woof adapt`

| option | what it does |
|---|---|
| `--descriptor JSON` | completed rw-wps.descriptor.v1 document |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--grib2-dump EXE` | expert override paired with --grib2-inventory |
| `--grib2-inventory EXE` | expert override paired with --grib2-dump |
| `--input FILE` | your own GRIB2 or NetCDF input file, matching the descriptor's declared format (repeat for every file in the series) |
| `--output-dir DIR` | directory for create-only adapter authorities and manifest |
| `--skeleton JSON` | create a review-required descriptor scaffold and stop |
| `--vtable VTABLE` | 11-column WPS Vtable selector authority. Required for GRIB descriptors, and never defaulted: this command adapts arbitrary sources, and quietly reaching for a GFS Vtable would mis-map every other product. Must be omitted for NetCDF descriptors, whose selectors name CF variables directly. A worked GFS example installs with the package -- <woof package>/authorities/Vtable.GFS.rw-wps |

## `woof adjoint-test`

| argument | what it does |
|---|---|
| `[case]` | a built-in case of the regional adjoint (storm32, storm32-radstep, storm32-diff6off, storm64, storm32-msf, storm48-real, storm48calm-real, storm48calm-real-diff6off, les-smag-kessler, les-smag-thompson, les-tke-kessler, les-tke-thompson, les256-smag-kessler, les256-smag-thompson, les256-tke-kessler, les256-tke-thompson, les48-smag-kessler, les48-smag-kessler-diff6off, les48-smag-thompson, les48-smag-thompson-diff6off, les48-tke-kessler, les48-tke-kessler-diff6off, les48-tke-thompson, les48-tke-thompson-diff6off): run its gates |

| option | what it does |
|---|---|
| `--ad-grad-prec {auto,f32,f64}` | regional: the arithmetic of the derivative: f32 (single: a third of the time and two thirds of the card memory on a card that is slow in double), f64 (double), or auto: f32 on a card whose double rate is 1/16 of its single rate or less, f64 elsewhere. Default: WOOF_AD_GRAD_PREC, then f64, which the checks are measured against. The forecast is the same bytes in each (docs/adjoint.md, 'Single-precision derivative') |
| `--allow-unproven-arch` | accepted and changes nothing since 3.0.11: kernels whose checks were measured on other card architectures run on this one with one log line naming the measured ones, and this command is that card's check |
| `--cloud-fraction {live,held}` | live (default): radiation's cloud fraction is differentiated; held: an approximation that omits the sensitivity of radiation to cloud fraction |
| `--columns POOL` | with --suite gfs_v17: a reference-harness pool (00_pool_before_get_prs_fv3.nc, CCPP standard names) to run the twins' gates on: tangent-linear against centred finite differences of the real slot for every input and output, switch columns named, the dot test |
| `--diff6-limiter-width W` | smooth the 6th-order filter's limiter in the derivative with width W (0, the default, is the exact derivative; docs/adjoint.md) |
| `--directions` | regional: finite-difference directions, comma-separated: white-all, white-dyn, smooth-dyn, white-qv, white-hyd, white-land, field:<name>, per-field (see docs/adjoint.md) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--grid` | forecast grid points per side for --strict (default 48) |
| `--json FILE` | write the full receipt here |
| `--kernels` | run the woof.ad self-test on woof's own coriolis and diffusion kernels |
| `--no-kernel-g2` | regional: skip the per-kernel dot tests |
| `--physics-options` | experimental: check the derivatives of the opt-in physics options pbl3d_opt, cloud_shadow_3d and p3_wet_ice_refl (woof.ad.physics_options) |
| `--reach` | experimental: check one offered kernel of each physics family the generator reaches among woof's own kernels (woof.ad.reach) |
| `--reference-python PYTHON` | regional: also compare with this interpreter's woof (for example a venv holding the released wheel); finite differences then come from it |
| `--spinup STEPS` | with --wrfinput: engine steps run from the folder's start before the window (default 0; nothing is recorded over them) |
| `--steps` | regional: window lengths in steps, comma-separated (default 1) |
| `--strict` | capture states from a forecast now (48x48x40, 30 steps) and check a 6-call window with 1, 3 and 6 checkpoint slots (the release-cut gate) |
| `--suite SUITE` | gfs_v17: the twins of the GFS v17 physics step (woof.ad.gfs_v17). Prints which slots of the step have a tangent-linear and adjoint and which schemes still lack one; with --columns, runs every existing twin's gates on real columns. Exit 0 when the whole step has a derivative and its gates pass, 1 when a twin's gate fails or a gate record is missing, 2 on a refusal, 5 when every gated twin passes and pieces are still refused by name (slots with no twin, or pieces outside the physics group that --columns does not gate) |
| `--trace-ice Q` | where a cell holds less than Q kg/kg of cloud ice, take Thompson's derivative to it at Q (0, the default, is the exact derivative, which can grow without bound over long moist windows; 1e-6 is the amount checked; docs/adjoint.md) |
| `--workdir` | regional: keep the gate files here |
| `--wrfinput DIR` | a WRF real-data start folder (wrfinput_d01, wrfbdy_d01, namelist.input), as woof run --wrfinput takes; read with RTE+RRTMGP radiation (--rrtmg-variant rte-rrtmgp), the only radiation the adjoint differentiates. One domain, a cold start and the supported suite; anything else is refused by name before the card is used |

## `woof bench`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof bench report`

| argument | what it does |
|---|---|
| `RUN_DIR` | the run's --outdir |

| option | what it does |
|---|---|
| `--dt SECONDS` | model time step, when the run records none |
| `--hours A-B` | time forecast hours A to B (e.g. 2-48) instead of the middle-to-last statistic |
| `--json` | print the result and its inputs as JSON |
| `--log FILE` | the `woof go` output captured to a file, for launch to done (default: the run's own launch.log) |

## `woof branch`

| argument | what it does |
|---|---|
| `CONFIG` | the config the source run used; the branch edits a copy of it and the restart identity check refuses any other |

| option | what it does |
|---|---|
| `--allow-shared-gpu` | UNSUPPORTED: permit another substantial CUDA compute context; device verification and the GPUWM UUID lock remain enforced |
| `--arwen-plus` | EXPERIMENTAL: WOOF-ArWen+, the fused fast paths, on every domain whose configuration they hold; a run they hold no part of is refused by name before anything is fetched (docs/arwen-plus.md). The same as ARWEN_PLUS=1 |
| `--directory-input-hash {inventory,content}` | how declared directory inputs (the static geography tree) are bound to this run's identity: 'inventory' (default) uses relative path, size, and mtime; 'content' reads every file and uses its SHA-256. Use 'content' when two runs being compared for byte identity stage their geography separately, and when an mtime-preserving change to that tree must not go unnoticed (docs/public/DETERMINISM.md). Also settable as WOOF_DIRECTORY_INPUT_HASH. |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--from CKPT\|latest` | explicit gpuwmrst_*.npz checkpoint to branch from, or 'latest' (default) for the newest valid set in --from-run |
| `--from-run RUNDIR` | the source run's output directory: woof run's --outdir, or the run folder woof go wrote (the checkpoints below it are found). Optional only when --from names a checkpoint file explicitly |
| `--gpu-uuid GPU-UUID` | physical GPU UUID to lock for a one-card run. With [devices] count > 1 use ids in CUDA_VISIBLE_DEVICES order |
| `--health-debug` | enable debug phase health attribution hooks |
| `--icechunk-delete-after-commit` | delete each history frame once the store has committed it, so the disk holds only the export's backlog; the model waits for space when the disk runs low (same as [output] icechunk_delete_after_commit) |
| `--icechunk-store URL` | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |
| `--keep-checkpoints N` | how many complete checkpoint sets the run keeps in its folder (default 1, enough to resume); 0 keeps every set, which a later branch or downscale from an earlier hour needs. Without it WOOF_KEEP_CHECKPOINTS decides when it is set |
| `--keep-member-files` | also keep every member's full history files; without it an ensemble keeps each member's surface fields and any-point column store |
| `--members N` | make an N-member ensemble with aggregate products |
| `--no-memory-gate` | run a case whose priced peak envelope exceeds this card's free memory anyway, as `woof go --no-memory-gate` does: the envelope is an upper bound and the card's own allocation then decides; a model state too big to build at all is still refused |
| `--no-supervise` | run the experiment in this process (escape hatch; disables fresh-process recovery and exclusive-GPU supervision) |
| `--outdir OUT` | the NEW run's output directory; it must be empty and must not be inside the source run |
| `--output-config TOML` | Read [output] formats and icechunk_store from TOML; CLI values override it |
| `--output-format FORMATS` | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |
| `--prep-timeout SECONDS` | optional preparation heartbeat timeout; default is no timeout until integration begins |
| `--prepare-only` | write the branch run directory, its config and its receipts, then stop without integrating -- the price-it-first step a what-if screen shows before committing a card |
| `--restart-roster JSON` | continue the exact original members from a durable ensemble restart roster |
| `--set KEY=VALUE` | a setting to change in the branched run, repeatable. Changeable from a checkpoint: run_seconds, time_step (a fixed-step run's, in seconds), restart_interval_s, acknowledgements, relocation.*, tiles.*, devices.*, output.*, simulated_radar.*, domain.<grid_id>.history_interval_s, domain.<grid_id>.history_begin_s, domain.<grid_id>.history_end_s, domain.<grid_id>.tiles.*, domain.<grid_id>.output.*, domain.<grid_id>.surface_energy_diag. Everything else is refused by name, because the restart identity binds it |
| `--supervisor-max-restarts N` | fresh-process recovery attempts (default 3) |

## `woof buildings`

| option | what it does |
|---|---|
| `--allow-odbl` | opt in to ODbL 1.0 footprints (--overture, or --footprints tagged overture, microsoft or osm): the product then carries their attribution, and a database derived from it that is shared publicly must itself be ODbL (default: refused) |
| `--bbox LON_MIN,LAT_MIN,LON_MAX,LAT_MAX` | --hex-mesh: only cells inside this lon/lat box get buildings (required on a global mesh) |
| `--cache DIR` | height source and Overture cache root (default: the high-resolution terrain cache) |
| `--default-height M` | height of footprints with no height, storeys or GEM-15 value (default: such footprints are left out) |
| `--domain N` | 1-based domain number (default: the innermost, the last one in the namelist) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--footprints PATH[:SOURCE]` | footprint file (GeoJSON or GeoParquet) and its source, one of 3dbag, ea-lidar, gem15-ndsm, ghsl-built-h, google-open-buildings, lidar-ndsm, microsoft, osm, overture, scotland-lidar, user (default user); repeat for more files |
| `--heights {auto,scotland-lidar,ea-lidar,gem15,ghsl,3dbag,none}` | building height source: auto (the default) is national lidar where published (Scotland, England; Open Government Licence), then GEM-15 (CC BY 4.0), then GHSL BUILT-H (CC BY 4.0), each filling what the one before left unknown; or one of them alone; 3dbag reads the 3DBAG footprints with heights (the Netherlands, CC BY 4.0); none reads no heights |
| `--hex-mesh GRID` | build the (1, nCells) product of a hex (MPAS) mesh instead: the grid file the forecast reads; pass the Earth-scaled static with --hex-static. A limited-area mesh (bdyMaskCell > 0 rings) builds over its interior and keeps the boundary rings free; a global mesh needs --bbox. Name the product in --obstacle-file |
| `--hex-static STATIC` | the mesh's static file, overlaid on --hex-mesh as the forecast does (its Earth-scaled metrics) |
| `--min-area M2` | GEM-15 alone: drop nDSM objects smaller than this (default 200) |
| `--namelist NAMELIST_WPS` | WPS namelist whose domain gets the product (one of --namelist and --hex-mesh) |
| `--ndsm DSM,DTM[:SOURCE]` | your own surface and terrain model GeoTIFFs (one grid; e.g. from USGS 3DEP lidar), first in the height chain; SOURCE is a source key (default lidar-ndsm); repeat for more pairs |
| `--no-gem15` | the older spelling of --heights none: heights then come from the footprints' own attributes or storeys only |
| `--no-overture-parts, --overture-parts` | with --overture, also fetch Overture's building_part rows and let them replace the building rows beneath them, so towers keep setbacks, crowns and spires (default: on with --overture; --no-overture-parts keeps the buildings-only product) |
| `--offline` | read height sources and Overture from the cache only |
| `--output NC` | buildings product to write (NetCDF); name it in [[domain]] obstacle_file |
| `--overture RELEASE` | fetch the Overture Maps buildings under the domain plus a halo (anonymous S3, ODbL 1.0; needs --allow-odbl) into --cache; RELEASE is a release id or latest (the default when given bare); combines with --footprints |
| `--resolution M` | footprint lattice spacing in metres (default: a quarter of the grid spacing, at most 5) |
| `--split-resolved N` | grey-zone split (opt-in): buildings at least N grid spacings across (square root of the plan area) go to --output, for obstacle_file; the rest to --subgrid-output, for urban_param_file; the receipt carries the drag and heat budget (default: no split) |
| `--storey-height M` | metres per storey for footprints with only a storey count (default 3) |
| `--subgrid-output NC` | with --split-resolved: the sub-grid buildings' product |
| `--tall-bins` | 20 m height bins from 300 to 600 m (and 800, 1000 m) instead of one 300-400 m bin, so tower crowns and masts keep their own heights (default off) |

## `woof case-catalog`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof case-catalog create`

| argument | what it does |
|---|---|
| `case_id` | the case's id, as list or search prints it |

| option | what it does |
|---|---|
| `--ack` | explicit native scientific acknowledgement; never inferred from catalog prose |
| `--card` | size the run for this card tier instead of measuring the card here |
| `--catalog` | custom JSON, TOML or ZIP catalog; defaults to the bundled historical cases |
| `--expected-catalog-sha256` | bind creation to the exact original catalog bytes displayed by preview |
| `--geometry-only` | validate and open declared geometry; defer GPU memory admission to target Review/Run |
| `--json` | emit compact JSON for the interface or scripts |
| `--native-overrides` | JSON shared/domains scientific overrides; validated against the native contract |
| `--out` | new experiment .toml; existing files are preserved |
| `--physics-profile` | explicit native profile replacing the catalog's selected profile |
| `--source-option` | listed source/initialization ID; default is the catalog's recommended option |
| `--tier {lower,recommended,upper}` | the case's size, each with its own domain, spacing and run length: lower, recommended (default) or upper |
| `--vram-gib` | size the run for a card with this many GiB of memory instead of measuring the card here |

## `woof case-catalog default`

| option | what it does |
|---|---|
| `--json` | emit compact JSON for the interface or scripts |

## `woof case-catalog export`

| option | what it does |
|---|---|
| `--catalog` | custom JSON, TOML or ZIP catalog; defaults to the bundled historical cases |
| `--json` | emit compact JSON for the interface or scripts |
| `--original` | export the exact original JSON/TOML bytes; default is normalized JSON |
| `--out` | the file the catalog is written to |

## `woof case-catalog list`

| option | what it does |
|---|---|
| `--catalog` | custom JSON, TOML or ZIP catalog; defaults to the bundled historical cases |
| `--event-kind` | only cases of this event kind, case ignored |
| `--json` | emit compact JSON for the interface or scripts |
| `--limit` | most cases to return, 1 to 1000 (default 100) |
| `--offset` | matching cases to skip, for paging (default 0) |
| `--query` | words that must all appear in a case's record, case ignored |
| `--source` | only cases with a start from this source |

## `woof case-catalog native-settings`

| option | what it does |
|---|---|
| `--json` | emit compact JSON for the interface or scripts |

## `woof case-catalog preview`

| argument | what it does |
|---|---|
| `case_id` | the case's id, as list or search prints it |

| option | what it does |
|---|---|
| `--catalog` | custom JSON, TOML or ZIP catalog; defaults to the bundled historical cases |
| `--json` | emit compact JSON for the interface or scripts |
| `--native-overrides` | JSON shared/domains scientific overrides; validated against the native contract |
| `--physics-profile` | explicit native profile replacing the catalog's selected profile |
| `--source-option` | listed source/initialization ID; default is the catalog's recommended option |
| `--tier {lower,recommended,upper}` | the case's size, each with its own domain, spacing and run length: lower, recommended (default) or upper |

## `woof case-catalog search`

| option | what it does |
|---|---|
| `--catalog` | custom JSON, TOML or ZIP catalog; defaults to the bundled historical cases |
| `--event-kind` | only cases of this event kind, case ignored |
| `--json` | emit compact JSON for the interface or scripts |
| `--limit` | most cases to return, 1 to 1000 (default 100) |
| `--offset` | matching cases to skip, for paging (default 0) |
| `--query` | words that must all appear in a case's record, case ignored |
| `--source` | only cases with a start from this source |

## `woof case-catalog show`

| argument | what it does |
|---|---|
| `case_id` | the case's id, as list or search prints it |

| option | what it does |
|---|---|
| `--catalog` | custom JSON, TOML or ZIP catalog; defaults to the bundled historical cases |
| `--json` | emit compact JSON for the interface or scripts |

## `woof cases`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--json` | emit the registry as JSON for a front end |

## `woof cds-credentials`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--json` | return safe credential status as JSON |
| `--save` | read endpoint and key as JSON from stdin and save privately |

## `woof cell-growth`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof cell-growth model`

| argument | what it does |
|---|---|
| `WRFOUT [WRFOUT ...]` | WRF history files, in time order |

| option | what it does |
|---|---|
| `--cell-dbz` | a cell is a connected area whose column-maximum reflectivity reaches this (default: %(default)s dBZ) |
| `--connectivity {4,8}` | 4 joins cells through edges only, 8 also through corners (default: %(default)s) |
| `--depth {cloud,eth}` | model depth: 10 dBZ echo top (default) or cloud top minus MU LCL |
| `--echo-top-dbz` | the echo top is the greatest height that reaches this (default: %(default)s dBZ) |
| `--narrow-km` | a cell narrower than this counts as narrow (default: %(default)s km) |
| `--out JSON` | the result file to write |
| `--wide-km` | a cell wider than this counts as wide (default: %(default)s km) |
| `--width {cell,updraft}` | width predictor: cloud-base updraft (default) or reflectivity-cell diameter |

## `woof cell-growth score`

| argument | what it does |
|---|---|
| `WRFOUT [WRFOUT ...]` | WRF history files, in time order |

| option | what it does |
|---|---|
| `--cell-dbz` | a cell is a connected area whose column-maximum reflectivity reaches this (default: %(default)s dBZ) |
| `--connectivity {4,8}` | 4 joins cells through edges only, 8 also through corners (default: %(default)s) |
| `--depth {cloud,eth}` | model depth: 10 dBZ echo top (default) or cloud top minus MU LCL |
| `--echo-top-dbz` | the echo top is the greatest height that reaches this (default: %(default)s dBZ) |
| `--narrow-km` | a cell narrower than this counts as narrow (default: %(default)s km) |
| `--out JSON` | the result file to write |
| `--radar {mrms,norway,opera}` | source.coop bkr composite store |
| `--radar-eth NPZ` | radar echo tops on the model grid: eth (time, y, x), m ASL |
| `--radar-npz NPZ` | radar already on the model grid: zc (time, y, x) dBZ, optional eth (m ASL) |
| `--tolerance-s` | radar scan to model time match (s) |
| `--wide-km` | a cell wider than this counts as wide (default: %(default)s km) |

## `woof cells`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof cells analyze`

| argument | what it does |
|---|---|
| `WRFOUT [WRFOUT ...]` | wrfout NetCDF file(s), a directory of them, or a glob; one domain per invocation, sorted by name (WRF's stamp order) |

| option | what it does |
|---|---|
| `--json` | print the analyze receipt as JSON |
| `--ladder BOTTOM:TOP:STEP` | the fixed height ladder titan sees, metres above sea level, cell centres (default 250:18000:250: 72 levels) |
| `--no-catalog` | stop after titan analyze; write no catalog |
| `--no-temperature` | export reflectivity only; by default the model temperature rides along on the ladder so titan reports each cell's mean temperature |
| `--out DIR` | the case folder; the series lands under <DIR>/<domain>/cells/<first-valid-day>/ |
| `--profile {legacy,severe,research,operational}` | titan threshold profile (default severe) |
| `--titan PATH` | the titan binary (a separate program WOOF-ArWen does not ship; without one, analyze is off); default resolves $WOOF_TITAN, then the bridge directories, then PATH |
| `--titan-config FILE` | a titan key=value config overriding the profile |

## `woof cells catalog`

| argument | what it does |
|---|---|
| `WRFOUT [WRFOUT ...]` | wrfout NetCDF file(s), a directory of them, or a glob; one domain per invocation, sorted by name (WRF's stamp order) |

| option | what it does |
|---|---|
| `--bundle DIR` | a titan analyze bundle (frames.jsonl, tracks.json, ...) |
| `--json` | print the catalog receipt as JSON |
| `--out DIR` | where the catalog files go |

## `woof cells export`

| argument | what it does |
|---|---|
| `WRFOUT [WRFOUT ...]` | wrfout NetCDF file(s), a directory of them, or a glob; one domain per invocation, sorted by name (WRF's stamp order) |

| option | what it does |
|---|---|
| `--json` | print the export receipt as JSON |
| `--ladder BOTTOM:TOP:STEP` | the fixed height ladder titan sees, metres above sea level, cell centres (default 250:18000:250: 72 levels) |
| `--no-temperature` | export reflectivity only; by default the model temperature rides along on the ladder so titan reports each cell's mean temperature |
| `--out DIR` | directory for input.tfs and export-receipt.json |

## `woof certify`

| option | what it does |
|---|---|
| `--band BAND` | acceptance band for this configuration; it is addressed by the configuration's SHA-256, and certify refuses a band keyed to another one |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--metrics-csv CSV` | matched-comparison metrics CSV for the run |
| `--out-verdict VERDICT` | write the verdict document here (it is printed either way) |
| `--run-capsule CAPSULE` | certification-capsule.json written by the run |
| `--wrf-reference-manifest MANIFEST` | WRF reference manifest naming the executable, build recipe, namelists and reference wrfout bytes the comparison was made against |

## `woof check`

`--met-em DIR` (in place of CONFIG) prices card memory from a WPS metgrid directory alone, the input of `woof run --met-em`: it reads no WPS_GEOG, so a machine with no geography staged gets the memory verdict and not exit 6.  The boundaries are priced at the directory's namelist.input `interval_seconds`, and with `--vram-gib` the figure is the one `woof check CONFIG --vram-gib` gives for the imported namelist pair.

| argument | what it does |
|---|---|
| `[CONFIG]` | experiment TOML (or legacy RunConfig TOML, wrapped as a one-domain experiment); omit only with --met-em DIR, or for woof check --json context-free box inventory |

| option | what it does |
|---|---|
| `--alloc` | construct every persistent allocation on the device, zero steps, report measured vs estimate (N0; GPU required) |
| `--budget-gib GIB` | declared allocation budget (free VRAM minus allocation reserve); estimate only |
| `--column-chunk COLS` | Radiation column-cap override (the first over-budget lever) |
| `--devices N` | price the run split into N resident slabs, one per card (or as [devices] ids places them): replaces [devices] count the way `woof go --devices N` does, and reports the memory envelope of every card and of the pinned host store |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--forcing-interval-s S` | override the configured or measured forcing cadence for memory sizing (otherwise defaults to ERA5 6-hourly) |
| `--free-gib GIB` | declared free VRAM before reserves, as used by the domain wizard; estimate only |
| `--json` | machine-readable report |
| `--met-em DIR` | price a WPS metgrid directory (met_em.d0*.nc and the producing namelist.input), the input of `woof run --met-em`, in place of CONFIG. Reads no WPS_GEOG: the met_em files carry the static fields |
| `--no-host-memory-gate` | report the HOST RAM of the forcing decode, the CPU preparation and a streamed forecast but do not refuse on it. The counterpart of `woof go --no-memory-gate` for the other budget: MemAvailable is a reading of this second, and a busy box can be momentarily short of RAM a run would have had |
| `--prepared-root DIR` | verify prepared forecast inputs and price their land cover and retained boundary tables; bind a finished bundle or its live prepared head; a woof go run folder's prepared/ binds the configuration that folder ran, as woof go --prepared-root does |
| `--rail-mib MIB` | whole-machine device residency ceiling: the budget is additionally capped at RAIL minus what every other process on the card already holds (read from NVML before this process touches CUDA). A property of the host, so there is no default |
| `--reserve-gib GIB` | override the calibrated reserve policy with a flat reserve |
| `--tiles {on,auto}` | with --met-em: price the run that woof run --met-em DIR --tiles MODE makes, with its [tiles] table |
| `--tiles-vram-gib GIB` | with --met-em --tiles: the [tiles] vram_budget_bytes the run is given |
| `--vram-gib GIB` | physical VRAM total of the card being sized for. A CEILING on the free figure, never a source of one: a declared --budget-gib plus the reserve can otherwise synthesise more free VRAM than the card physically has |
| `--wps-namelist FILE` | WPS namelist bound by a single-domain prepared bundle (otherwise the go run folder's own namelist, else the config's sibling namelist) |

## `woof companion-domains`

| option | what it does |
|---|---|
| `--availability` | report why each installed physics option is open or closed to a draft |
| `--capabilities` | report the actions, presets and limits this door offers, and write nothing |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--repairs` | check compatible physics replacements without writing a candidate |
| `--request` | a domain edit request document; the candidate it publishes carries every file its route reads, named in the result's route_companions |

## `woof companion-forcing`

| option | what it does |
|---|---|
| `--capabilities` | print the forcing providers, products, cadences and members this command accepts, and stop |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--request` | a JSON request (256 KiB at most) that edits the forcing source, cadence or member of a saved configuration |
| `--schedule-request` | a JSON request (256 KiB at most) that changes the run's duration through the configuration and forcing records |

## `woof companion-query`

| argument | what it does |
|---|---|
| `config` | the saved experiment configuration to read |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof companion-setups`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof companion-setups save`

| option | what it does |
|---|---|
| `--config CONFIG` | forecast configuration TOML to save as a setup |
| `--library DIR` | setups library directory the setup folder is created in |
| `--name NAME` | name to save this setup under; 1 to 80 characters |

## `woof companion-setups start`

| argument | what it does |
|---|---|
| `SETUP` | saved setup.toml to start a forecast from |

| option | what it does |
|---|---|
| `--cycle CYCLE` | source cycle as YYYY-MM-DDTHH (UTC), or latest |
| `--forecast-start-hour N` | forecast lead in hours after the cycle the run starts at |
| `--hours H` | forecast duration in hours |
| `--name NAME` | name of the new forecast |
| `--out TOML` | path of the new configuration TOML to write |

## `woof compose-source`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--jobs` | parallel frame readers (0: available cores) |
| `--manifest` | the moving-segment manifest that names the exports to compose |
| `--out` | folder for the composed inputs, inputs.txt and composition.json |
| `--prepare` | pass remaining options to woof prep using the composed inputs and supplements |

## `woof cycle`

| option | what it does |
|---|---|
| `--accept-snap-offset-seconds` | largest analysis-time offset from the parent-step lattice this run will accept by name (default 0.0: the time must land on a step) |
| `--allow-placement-clamp` | accept a placement clamped into the parent instead of refusing it (default off; a clamp is always receipted either way) |
| `--analysis-increment CYCLE=PATH` | the analysis increment applied at CYCLE, as an npz keyed by PROGNOSTIC FIELD NAME. Repeatable. Use CYCLE=null for an explicit NULL ARM (a zero increment that must be bit-stable through the anchor). The three-hash ingestion gate needs both arms to mean anything |
| `--child-dt-seconds` | child model step; must divide the parent step exactly (default: the parent step) |
| `--child-dx-m` | child grid spacing in metres (default 1000.0); must divide --parent-dx-m exactly |
| `--child-nx` | child grid points west-east (default 199) |
| `--child-ny` | child grid points south-north (default 199) |
| `--child-slots` | identically shaped dormant nests reserved at t=0 (default 0). The RESERVATION is fixed and the PLACEMENT is arbitrary: that is what keeps VRAM deterministic while a child can be anywhere |
| `--cycle-seconds` | model seconds between cycle boundaries; must be a whole number of parent steps |
| `--cycles` | how many cycles to run |
| `--dry-run` | print the boundary lattice and the resolved child ratios, refuse invalid combinations, and write nothing |
| `--epoch-anchor ISO8601` | the parent init's config_start_time (UTC); the ONLY datetime in the cycling spine, every other time is an integer tick from it |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--max-forecast-only-cycles` | consecutive cycles allowed with no analysis before the run halts STALE_ANALYSIS_BUDGET_EXHAUSTED (default 3): forecast-only is legitimate, forecast-only forever is a run that stopped being a DA cycle |
| `--min-separation-km` | two children are never planted on one storm (default 40.0). A request inside this radius of an assigned child is REFUSED by name, never silently dropped |
| `--no-resume` | start again at cycle 1 |
| `--parent-dt-seconds` | parent model step; must be a whole number of milliseconds and divide --cycle-seconds (default: 120 s when it divides the cycle, else the largest step that divides both 120 s and the cycle, e.g. 60 s for a 15-minute cycle) |
| `--parent-dx-m` | the parent's grid spacing in metres. Required with a placement provider: the child/parent refinement ratio is derived from it and a guessed spacing silently changes every placement |
| `--parent-geo-file PATH` | XLAT/XLONG for the parent's mass grid: a radar-grid NetCDF or an npz carrying both. Defaults to the first --placement-obs-file, whose grid IS the target model grid by contract |
| `--parent-kind {mpas-cuda,mpas-cuda-frames,arwen,replay}` | which engine advances the parent |
| `--parent-mesh-id ID` | the mesh identity written into every anchor. No default: an identity the spine guessed is an identity no downstream reader can trust |
| `--parent-state GLOB` | the parent's state series: a glob of npz frames in the SAME on-disk shape tools/cycle_mpas_leg.py --history reads (flat npz: prognostic fields, time_seconds, and the derived diagnostics beside them). Required for a real run; --dry-run does not need it |
| `--placement-obs-field NAME` | which observation plane the obs provider places on (default z_obs). The radar-grid contract ships z_obs, z_max and z_mean side by side and calls the choice the consumer's; an absent name is refused naming what the file does carry |
| `--placement-obs-file PATH` | radar-grid observation file the obs provider places on. Repeatable, ONE PER CYCLE in order; a single file is reused for every cycle. A storm that never moves between cycles is the defect that hid child retirement for a week |
| `--placement-provider {tracker,schedule,obs,none}` | where each cycle's child placements come from (default none: parent-only cycling) |
| `--placement-threshold` | trigger value a peak must reach to earn a child, in the placement field's own units (default 40.0) |
| `--placement-tracker-field NAME` | which PARENT plane the tracker provider places on (default composite_reflectivity) |
| `--port-config PATH` | the port's case configuration JSON. Required for a model parent kind |
| `--port-root PATH` | the MPAS port checkout the forecast worker runs from. Required for a model parent kind |
| `--port-steps` | dycore steps per cycle boundary. Required for a model parent kind; the step RECEIPTS the worker returns are counted against this number, and a leg that ran fewer steps than asked cannot earn the mpas-cuda stamp |
| `--port-timeout` | seconds to wait for one forecast segment (default: no timeout) |
| `--render-products LIST` | which products each boundary is drawn into ROOT/png as it lands, from its frame in ROOT/wrfout: a comma-separated list of catalog slugs, 'all', or 'none' to draw nothing (default: the renderer's default set). A boundary is drawn when the parent's planes sit on a latitude/longitude grid: its own XLAT/XLONG, --parent-geo-file or the first --placement-obs-file |
| `--resume` | continue after the last completed cycle in the ledger (default) |
| `--retire-below-strength` | a child with less than this much signal under it is retired and its reservation returns to the pool. Required with a placement provider and deliberately has NO default: its units are the trigger field's, so a default would be a hardcoded threshold for somebody else's field |
| `--root` | cycle root; the ledger, anchors and per-cycle receipts all live here |

## `woof cyclone-setup`

| option | what it does |
|---|---|
| `--accept-fit FIT_ID` | save only the exact reviewed proposal identified by fitting.fit_id |
| `--accept-licence LICENCE` | explicitly accept a model row's exact restricted/unresolved weight licence; repeat for multiple licences |
| `--advisory-position LAT,LON` | advisory center; bounds the field search and is the last fallback |
| `--card` | a tier (12gb/16gb/24gb/32gb), a size ('10gb') or a model with a recorded size ('RTX 3080') |
| `--cycle` | the source cycle, YYYY-MM-DDTHH or YYYYMMDDHH, on the source's own cycle hours; latest (the default) only for --latest-map |
| `--earth2-ic-source NAME` | Earth-2 forecast sources: the analysis the model starts from (written as [fetch].earth2_ic_source); an Earth-2 analysis (earth2-healda-v2, earth2-aida) lets --cycle carry a minute (YYYY-MM-DDTHH:MM) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--hardware-json` | target hardware snapshot with measured card capacity, as on woof domain; no local probe |
| `--history-interval SECONDS` | how often the 12 km parent writes a wrfout (default 3600) |
| `--hours` | forecast hours (default 6) |
| `--inner-nest RATIO,KM` | a third domain centred in the following nest and moving with it: RATIO to the following nest (3 turns 3 km into 1 km) and its side in km |
| `--isftcflx {0,1,2,3}` | surface flux over water on both grids (WRF isftcflx), as `woof domain --isftcflx`; default: 1, the tropical cyclone drag, which levels off in strong wind (0 is the suite's standard roughness) |
| `--json` | emit the JSON result (the default) |
| `--latest-map` | draw the selection map of --cycle at the lead the run starts at, to pick the centre on, and stop |
| `--list-sources` | emit the planable sources with their members, cycle hours, forcing interval and coverage envelope |
| `--member MEMBER` | track member id with --tracks; otherwise member in the source route grammar |
| `--model MODEL` | optional model selection for a registry acquisition owner |
| `--name` | configuration name (default: the selected source's own title) |
| `--nest-budget-gib GIB` | grow the following nest, square and in whole parent cells, to the largest the priced tree holds inside this much memory; the parent is unchanged and the preset nest is the floor |
| `--nest-cells N` | the following nest's side in its own cells (a multiple of the parent ratio), instead of the preset or --nest-budget-gib |
| `--nest-history-interval SECONDS[,SECONDS]` | how often the following nest writes a wrfout (default 900); a longer interval is how a multi-day run fits its disk |
| `--nest-km {3.0,2.5}` | nest spacing; 2.5 km authors a 10 km parent at ratio 4 |
| `--out` | the configuration TOML to write, with its .cyclone.json receipt beside it; an existing file is never overwritten (omitted: print the plan only) |
| `--point` | the storm centre, LAT,LON in decimal degrees |
| `--quicklook-interval SECONDS` | a quick-look subset on the finest domain every SECONDS between its full frames (quicklook/wrfout_dNN_*); must divide that domain's history interval |
| `--search-area S,W,N,E` | limit track selection by position at the cycle within these bounds |
| `--seed-fields NPZ` | canonical source-analysis arrays carrying that source's own cycle and member identity, to locate the center from |
| `--seed-radius-km` | how far from the advisory position the field search may look |
| `--source SOURCE` | forcing source to initialize from (default gfs); --list-sources prints the planable set |
| `--start-hour N` | forecast lead of the selected cycle to begin at (default: the source's first published lead, 0 -- the analysis -- for every source that publishes one); the run initialises from fN and is forced from fN onward at the source's own cadence |
| `--storm auto\|ID\|NAME` | strongest eligible system at the cycle, or a track id, ATCF id or storm name |
| `--target-host-memory-json` | target host-memory snapshot for a --card or --vram-gib budget, as on woof domain |
| `--tiles {off,auto,on}` | [tiles] mode of the configuration (default auto: stream a domain the card cannot hold) |
| `--track-cache` | cache for automatic best-track acquisition |
| `--track-source {auto,nhc,hurdat2,ibtracs,jtwc}` | observed best-track archive used when no --tracks file is supplied |
| `--tracks FILE` | track JSON or CSV guidance for selection and placement only |
| `--vram-gib` | card memory in GiB (alternative to --card) |

## `woof dev`

| argument | what it does |
|---|---|
| `[COMMAND]` | the tool to run |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof doctor`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--json` | emit the checks as JSON |
| `--since VERSION` | print what changed for an existing user between VERSION and this install (the results that move on a bare configuration, and the checkpoints and namelists that stop loading), then exit 0 without running the estate checks. The same note is printed once, automatically, on the first doctor run after an upgrade |
| `--source {20crv3,20crv3-cf,aifs,aigefs,aigfs,aorc,earth2,earth2-ace2,earth2-aida,earth2-aifs,earth2-aifs-ens,earth2-aifs2,earth2-aifs2-ens,earth2-atlas,earth2-atlas-crps,earth2-atlas-si,earth2-aurora,earth2-aurora15,earth2-aurora15-6h,earth2-aurora15-ensemble,earth2-aurora15-ensemble-6h,earth2-corrdiff,earth2-derived-ws10m,earth2-dlesym,earth2-dlwp,earth2-fcn,earth2-fcn3,earth2-fengwu,earth2-fuxi,earth2-fuxi-s2s,earth2-gencast-mini,earth2-graphcast-operational,earth2-graphcast-small,earth2-healda-v2,earth2-interpmodafno,earth2-pangu,earth2-sfno,earth2-stormcast,earth2-stormcast-conus,earth2-ucast,earth2-weathernext-cyclones,earth2-weathernext-cyclones-mini,earth2-weathernext2,earth2-weathernext2-mini,earth2-weathernext2-model2,earth2-weathernext2-model3,earth2-weathernext2-model4,earth2-windgust,ecmwf-ens,ecmwf-open-data,ecmwf-open-data-0p1,era5,era5-l137,era5-land,gdas,gefs,gefs-reforecast,gefs-reforecast-land,gefs-reforecast-weekly,gefs-v11,gefs-v11-flat,gem-gdps,gem-hrdps,gem-rdps,gfs,gfs-pressure,hafs-a,hafs-b,hex-global,hgefs,hiresw,href,hrrr,hrrr-ak,hrrr-native,hrrr-prs,icon-d2,icon-eu,icon-global,icon-global-ml,mapped,met-office-global,nam,nam218,narr,nbm,ncep-r1-seaice,ngen-csv,nwm-retrospective-forcing,rap,rap-native,rap-native-na,rap13,refs,rrfs,rrfs-a,rrfs-ens,rrfs-ens-ak,rrfs-ens-hi,rrfs-ens-pr,rrfs-firewx,rrfs-public,rtma,sref,ukv,urma,wrf}` | report only this data route's own resolution (repeatable) alongside the shared estate: what its preparation will decode with, and the byte transport its fetch will use. The choices are the source registry -- the same list `woof fetch` and `woof prep` take. Omitted, every route this build knows is reported |

## `woof domain`

| option | what it does |
|---|---|
| `--accept-licence LICENCE` | explicitly accept a model row's exact restricted/unresolved weight licence; repeat for multiple licences |
| `--ack ID` | declare a governed experiment, written verbatim into the emitted [experiment].acknowledgements. Repeatable. This door used to write the nocturnal declaration for you, which silenced the load guard at check/run/go/run-plan and both prepared runners for the life of the file; it no longer does, and refuses instead. The id it accepts is asymmetric-radiation-nocturnal-window-v1: a longwave-OFF suite over a window that includes local night, which you are running deliberately as a daytime-only experiment |
| `--boundary-cycle YYYY-MM-DDTHH` | with --initial-source: the --source run that gives the boundaries, at or before --cycle (the start hour, any hour of the analysis). The run named is the run used: its lead at the start is --cycle minus this run, and a run that does not reach the end of the forecast is refused by name |
| `--buffer-km KM[,KM...]` | with --polygon, nonnegative geometry buffer in kilometres; one value applies to every domain, or supply exactly one outer-to-inner value per level. Every value is measured from the polygon itself, not from the next inner grid: '800,300,0' puts the outer grid 800 km from the polygon, about 500 km beyond the middle one. With --ladder auto, a multi-value list selects the preset of that depth (default: zero) |
| `--cadence HOURS` | hours between the boundary times, validated against the selected product (default: every hour the source publishes over the whole run, so ERA5 and GFS to hour 120 are hourly); required for a source that declares no cadence of its own (hex-global, mapped), where it is the spacing of the history files handed to woof prep |
| `--cadence-minutes MINUTES` | boundary spacing in minutes, for a source that declares no cadence of its own (hex-global: a hex parent's history frames, e.g. 15); a whole number of hours is the same as --cadence |
| `--card` | GPU to size for: a tier (12gb/16gb/24gb/32gb), a size ('10gb'), a model with a recorded size ('RTX 3080', '5070 Ti') or a cloud part ('h100-80gb', 'a100-40gb', 'l40s', 'a10g'); sets the VRAM budget with no local probe. With no --card, --vram-gib or --hardware-json the wizard MEASURES the local card's capacity (short-lived probe, suppressed by GPUWM_NO_LOCAL_GPU) and refuses, naming both flags, when there is nothing to measure |
| `--chain R1,R2,...` | custom nest refinement ratios, integers in [2, 8] (e.g. --root-dx 3 --chain 4 for 3 km -> 750 m); omit for a single domain at --root-dx. Sized by the same estimator fit loop as the presets |
| `--clock {auto,adaptive,fixed,tropical-adaptive}` | how the run steps. adaptive: each grid starts at the emitted time_step and then follows its own Courant number between 3 and 8 s per km of its spacing, or 12 at 4 km and finer (WRF's use_adaptive_time_step, written into [shared]); the terrain clock still caps it over steep ground at launch. fixed: one step throughout. auto (default): adaptive when every grid starts inside those bounds and lies within the 500 m to 12 km spacings the terrain clock measured, fixed otherwise. adaptive on a grid outside the bounds is refused, naming the grid. tropical-adaptive (opt-in, \|lat\| < 25 only): adaptive from 2.5 s per km, which stays each grid's floor, with the vertical Courant number capped at 1.0 (target_cfl), w_damping on and steps growing at most 5% per step; not byte-identical with the fixed clock |
| `--cumulus {suite,grid}` | who decides the root's cumulus scheme. suite: the suite's own scheme at any spacing (what naming --physics-profile means when this is left out). grid: each grid runs a scheme or none by its own spacing: one at 4 km and coarser, none on a root finer than the 4 km convection-permitting bound, where the dynamics resolve deep convection (what an unnamed suite gets) |
| `--cycle YYYY-MM-DDTHH\|latest` | the forcing CYCLE (UTC), which is the run's start time unless --forecast-start-hour moves it; 'latest' probes the public mirrors for the newest complete gfs/hrrr cycle covering the whole window and prints what it picked; sources without a probe use their declared publication delay) |
| `--data-dir DIR` | explicit forcing directory; automatic go launches otherwise manage request-specific downloads. Manual acquisition and ERA5 paths default to data/<name> |
| `--dzbot X` | lowest layer depth in m for WRF compute_eta level generation (auto_levels_opt 2; WRF default 50); any of these generates --nz levels to the model top, unset ones take WRF's own default; with --eta-band/--eta-bias-heights it feeds the band-biased generator instead (default there 10 m) |
| `--dzstretch-s X` | layer stretch factor near the surface for WRF compute_eta level generation (auto_levels_opt 2; WRF default 1.3); any of these generates --nz levels to the model top, unset ones take WRF's own default |
| `--dzstretch-u X` | layer stretch factor aloft for WRF compute_eta level generation (auto_levels_opt 2; WRF default 1.1); any of these generates --nz levels to the model top, unset ones take WRF's own default |
| `--earth2-batch-root` | shared generated-member batch directory |
| `--earth2-batch-size` | members per admitted GPU sub-batch |
| `--earth2-ic-source` | the analysis the model starts from (era5, gfs, hrrr, ifs, or an Earth-2 analysis earth2-healda-v2 / earth2-aida, which lets --cycle carry a minute) |
| `--earth2-members` | complete comma-separated noise-id roster |
| `--earth2-weights-package` | local pinned model weight package |
| `--era5-product {reanalysis,ensemble_members}` | explicit ERA5 product; default reanalysis has no member axis |
| `--era5-provider {cds,arco}` | ERA5 provider (default: cds when a Copernicus CDS key is present, otherwise the keyless arco store); ensemble_members requires CDS |
| `--eta-band LO:HI:N[:msl\|agl]` | repeatable: at least N mass levels between heights LO and HI in metres ABOVE MEAN SEA LEVEL (GPS altitudes are MSL), or above the ground with a trailing ':agl', e.g. 15000:25000:100 (with --p-top-pa 1000: the default top is ~20.6 km) or 0:2000:41:agl. Selects the height-band-biased eta generator: --nz levels (default 256) from --dzbot to the model top, every level a band does not need placed by a uniform density that coarsens through the zdamp sponge |
| `--eta-bias-heights LIST\|FILE` | target heights in metres MSL: a comma list, a file of numbers, or a track file of time,lat,lon,height rows (the last field is read): their smoothed histogram is added to the band generator's level density. Selects the band generator |
| `--eta-bias-weight W` | weight of --eta-bias-heights against the uniform baseline density (default 1: half the free levels follow the targets) |
| `--eta-levels LIST\|FILE` | explicit full eta levels, 1 -> 0 strictly decreasing, as a comma list or a file of numbers; nz is their count minus one. Excludes --dzbot/--dzstretch-s/--dzstretch-u/--max-dz |
| `--eta-max-stretch R` | band generator: largest ratio between adjacent layer depths, either direction (default 1.08) |
| `--eta-reference {standard,wrf-base}` | band generator: atmosphere heights become pressures in -- 'standard' (US 1976, default; places stratospheric bands where the real stratosphere has them) or 'wrf-base' (the model's own dry base state, a 200 K isotherm above ~13 km) |
| `--eta-surface-m M` | band generator: ground elevation in m MSL of the reference column heights are converted over (default 0); ':agl' bands are measured from it |
| `--eta-write FILE` | also write the emitted column's eta levels to FILE, one per line with its dz profile as # comments -- readable back by --eta-levels FILE |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--forcing GRIB` | era5: explicit forcing GRIB path(s) already on disk (default <data-dir>/era5-combined.grib) |
| `--forecast-start-hour K` | initialize the run from the cycle's f{K} FORECAST lead instead of its analysis, so start_time = cycle + K h and the boundaries come from f{K+i}. This is how a window deep in a forecast (say f174..f240) is reached without integrating from f000. Every source whose registry row publishes forecast leads takes it; a row that declares none refuses it by name. The initial condition is then itself a K-hour forecast, and every receipt says so |
| `--geog-root DIR` | staged WPS_GEOG tree, saved for every source (default ${GPUWM_CASE_DATA_ROOT}/WPS_GEOG) |
| `--grid NXxNY` | root grid in cells, west-east x south-north (e.g. 500x500), written exactly instead of the size the fit chooses around --point; the forcing area and the memory check of the written file follow this grid, and the projection, suite and time step are the wizard's own. One domain only: give --root-dx KM and no --chain |
| `--hardware-json` | selected target hardware snapshot with measured GPU capacity, available memory and device profile; no local GPU probe |
| `--history-interval SECONDS` | how often the ROOT domain writes a wrfout, in seconds (default 3600). A whole number of seconds. The time step is chosen to divide it; with a step you wrote yourself that does not, each frame is written on the first step at or after its interval, as WRF does |
| `--hours N` | forecast length (run_seconds = N*3600) |
| `--initial-source SOURCE` | start the run from a separate analysis while --source gives the boundaries: a packaged mapped source (hrrr-native: HRRR's own analysis) or a blended start row (hrrr-gfs: HRRR's analysis where its grid reaches, the boundary source's start elsewhere, tapered over 300 km). Written as [fetch].initial_source; --source must run the staged (mapped) chain (gfs-pressure for GFS 0.25). A blend over a domain outside the inside source's grid is refused here, before any download |
| `--isftcflx {0,1,2,3}` | surface flux over water on every grid (WRF isftcflx): 0 the surface layer's standard roughness, 1 Donelan drag with constant heat and moisture roughness (the tropical cyclone option), 2 Donelan drag with Garratt heat and moisture roughness, 3 Taylor-Yelland drag (MYNN surface layer only). Default: the suite's own (0) |
| `--ladder {12,12-3,12-3-1,12-3-1-0.5,auto}` | preset nest dx chain in km (default: one domain, 3 km for a source whose own grid is 3 km or finer (HRRR, RRFS, HRDPS, ICON-D2) and 12 km for every other source; same as the interactive session). Nest trees are explicit opt-in: a deeper preset, `auto` (the deepest preset that fits the card), or --root-dx / --chain for anything else; their closing block names the tree runner they route to |
| `--lake-model {off,clm}` | inland lakes on every grid (WRF sf_lake_physics). off: a lake keeps its start water temperature and ice all run. clm: WRF's CLM lake column (experimental) cools, mixes and freezes every lake cell through the run, started from the start's lake skin and ice, with the WPS lake_depth bathymetry (woof fetch-geog --datasets lake_depth). Default: the suite's own |
| `--les-below-m METRES` | write the resolved-turbulence closure (PBL off, a 3-D closure, isotropic mixing) on every real-data domain at or below this spacing (default 250 m; 0 never) |
| `--les-closure {smagorinsky,tke}` | the 3-D closure an LES domain runs: smagorinsky (km_opt 3, the default) or tke (km_opt 2, 1.5-order prognostic TKE) |
| `--les-inflow-seeding {on,off}` | cell perturbations on the inflow faces of an LES nest whose parent runs a 1-D PBL (default on) |
| `--max-dz X` | deepest allowed layer in m for WRF compute_eta level generation (auto_levels_opt 2; WRF default 1000); any of these generates --nz levels to the model top, unset ones take WRF's own default; with --eta-band/--eta-bias-heights it caps the band-biased generator's layers instead (no cap there by default) |
| `--member` | ensemble trajectory member; defaults to the route's control |
| `--model` | model key from this source's declared model table |
| `--mosaic-cat` | Noah mosaic tile count on every grid (WRF mosaic_cat) |
| `--mosaic-urban-canopy {dominant,every_tile}` | where Noah mosaic runs the urban canopy with sf_urban_physics = 1: dominant (WRF's rule, the default: only cells that are mostly urban) or every_tile (also the town tiles of mostly rural cells) |
| `--name` | experiment name (default derived from the center) |
| `--nest-history-interval SECONDS[,SECONDS...]` | the same, for the NESTED domains (default 900): one value for every nest, or one per nest, outer to inner (1800,600 is d02 every 30 min and d03 every 10 min). Nests write more often than the root by default because resolving what the root cannot, over a shorter window, is the point of running one. Ignored for a single-domain ladder |
| `--nz N` | vertical mass levels (default: 49); resamples the default eta ladder while preserving its stretching |
| `--out TOML` | emitted experiment TOML path |
| `--p-top-pa PA` | model top pressure in Pa, written as [shared].p_top (default: 50 hPa, raised where the source's column stops lower); refused above the top the source can supply |
| `--physics-choices JSON` | schemes to run in place of the suite's own, family by family, as the physics composer picks them: '{"microphysics": "thompson-mp8", "pbl": "myj", "surface_layer": "eta-similarity"}'. Checked by the engine the way `woof physics-catalog --check` checks them and written into the config the way `--into` writes them, on every size the fit tries, so the card is priced for the schemes that run. The suite (--physics-profile, or the default at the finest grid) is the base the choices change; no suite is asserted, so a mix no named suite matches runs as written |
| `--physics-profile {morrison-mp10-ysu-mm5-noah-kf-rte-rrtmgp-v1,nssl2-mp18-ysu-mm5-noah-kf-rte-rrtmgp-wrf-comparison-candidate-v1,nssl2-mp18-ysu-mm5-noah-kf-rrtmg-legacy-wrf-comparison-candidate-v1,thompson-mp8-ysu-mm5-noah-rte-rrtmgp-v1,thompson-mp8-ysu-mm5-noah-rrtmg-legacy-v1,thompson-mp8-shinhong-mm5-noah-rrtmg-legacy-v1,p3-mp50-ysu-mm5-noah-rrtmg-legacy-v1,wsm6-mynn-mynn-noah-rte-rrtmgp-v1,wsm6-mynn-mynn-ruc-rte-rrtmgp-v1,thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1,thompson-mp8-ysu-mm5-noah-dudhia-daytime-v1,wsm6-ysu-mm5-noah-no-radiation-v1,wsm6-mynn-mynn-noah-no-radiation-v1,wsm6-ysu-mm5-ruc-no-radiation-v1,wsm6-mynn-mynn-ruc-no-radiation-v1,thompson-mp8-mynn-mynn-ruc-dudhia-v1,kessler-mp1-ysu-mm5-noah-dudhia-v1,thompson-mp8-mynn-mynn-ruc-monthly-rrtmg-legacy-v1,thompson-mp8-mynn-mynn-ruc-monthly-solar-rrtmg-legacy-v1,thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1,wsm6-ysu-mm5-noahmp-no-radiation-v1,wsm6-mynn-mynn-noahmp-no-radiation-v1,wsm6-mynn-mynn-noahmp-rte-rrtmgp-v1,20crv3-wsm6-ysu-mm5-noah-kf-rte-rrtmgp-v1,morrison-mp10-ysu-mm5-slab-kf-rte-rrtmgp-v1,lin-mp2-ysu-mm5-noah-rrtmg-legacy-v1,ferrier-aligo-advect-mp15-ysu-mm5-noah-rrtmg-legacy-v1,goddard4ice-mp7-ysu-mm5-noah-rrtmg-legacy-v1,morrison-aero-mp40-ysu-mm5-noah-rrtmg-legacy-v1,thompson-mp8-ysu-mm5-noah-cam3-v1,thompson-graupel-hail-mp38-ysu-mm5-noah-kf-rrtmg-legacy-v1,wsm6-ysu-mm5-noah-osas-rrtmg-legacy-v1,wsm6-ysu-mm5-noah-nsas-rrtmg-legacy-v1,ccpp-tke-edmf-thompson-mm5-noah-gf-rte-v1,wsm6-eeps-mm5-noah-dudhia-sw-v1,thompson-mp8-ysu-mm5-noah-grell-devenyi-rte-rrtmgp-v1,thompson-mp8-ysu-mm5-noah-ucm-rte-rrtmgp-v1,thompson-mp8-ysu-mm5-noahmp-rte-rrtmgp-v1,thompson-mp8-mynn-mynn-noahmp-rte-rrtmgp-v1,wdm5-mp14-ysu-mm5-noah-grell-freitas-rte-rrtmgp-v1,wdm7-mp26-ysu-mm5-noah-grell-freitas-rte-rrtmgp-v1,milbrandt2mom-mp9-ysu-mm5-noah-ntiedtke-rrtmg-legacy-v1,wdm6-mp16-ysu-mm5-noah-grell-freitas-rte-rrtmgp-v1,thompson-aerosol-mp28-myj-eta-noah-rte-rrtmgp-v1,wsm6-sase-revised-mm5-noah-closure-supplied-v1,wsm6-pbl-off-mm5-noah-tke-1-5-order-v1,wsm6-pbl-off-mm5-noah-smagorinsky-3d-v1,wsm6-pbl-off-mm5-noah-constant-k-v1,thompson-mp8-pbl-off-mynn-noahmp-tke-1-5-order-rte-rrtmgp-v1,wsm6-ysu-mm5-ssib-rrtm-dudhia-v1,tempo-mynn-mynn-ruc-rte-rrtmgp-v1,thompson-mp28-mynn-gsd41-mynn-ruc-grell-freitas-rrtmg-legacy-v1,thompson-mp8-mynn-mynn-noahmp-rte-rrtmgp-les-nest-v1}` | shipped physics suite to emit; taken verbatim from the registry the prepared-forecast runner validates against, so the emitted config passes its guard as written. Read the resolved radiation selectors: a suite with shortwave ON and longwave OFF is a daytime-only experiment; selecting it for a window that includes local night is REFUSED unless you declare it yourself with --ack. A TREE suite (thompson-mp8-mynn-mynn-noahmp-rte-rrtmgp-les-nest-v1) runs its root template on d01 and its nest template on every nest, so it needs a ladder with at least one nest. (--source era5, the default source for a past date, binds morrison-mp10-ysu-mm5-noah-kf-rte-rrtmgp-v1; a run whose finest grid is under 1 km binds thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1 instead, on every source whose route admits it; a run whose finest grid is under 4 km binds thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1 instead, on every source whose route admits it; a run whose finest grid is 4 km or coarser binds thompson-mp28-mynn-gsd41-mynn-ruc-grell-freitas-rrtmg-legacy-v1 instead, on every source whose route admits it; every source has its own computed default and its own admissible set -- `woof run-plan --physics-profiles` prints the whole table) |
| `--point LAT,LON` | domain center in decimal degrees. \|lat\| 90 is refused. A point carries no extent, so the fit chooses one: the largest layout the budget affords, capped at --point-extent-km per axis, kept within the projection envelope, and kept to less than one trip around the globe in longitude. These caps SHRINK the domain rather than refuse it, and the plan summary states which one bound; the pole refusal is left for a center so close to one that even the smallest layout contains it. Draw a --polygon to ask for more ground than the cap. The projection is auto-selected from \|lat\| (<25 Mercator, 25-60 Lambert conformal, >60 polar stereographic) unless --projection is set. Negative (southern/western) values work in both forms: --point -33.87,151.21 and --point=-33.87,151.21 |
| `--point-extent-km KM` | largest root extent a --point request is sized to, on the longer root axis (x); the root keeps the ladder's 5:4 shape, so y is 0.8 of it (default 6000). The projection pole, one trip around the globe, the source's coverage and the card still bound the fit; an extent below the smallest root the ladder hosts gets that root. The plan summary states the extent used |
| `--polygon GEOJSON` | local GeoJSON Polygon, MultiPolygon, Feature, or FeatureCollection; the minimum antimeridian-aware bounds supply the center and every emitted level is fitted around the geometry |
| `--projection {auto,lambert,mercator,polar}` | map projection override (default: auto by center latitude; all three are oracle-gated against WRF v4.6.1 module_llxy) |
| `--quicklook-interval SECONDS` | a quick-look stream on the FINEST domain: a small subset (--quicklook-vars) every SECONDS between its full frames, written to quicklook/wrfout_dNN_<time>. Must divide that domain's history interval. Measured 13 B a cell against 172 for a full frame |
| `--quicklook-vars VAR[,VAR...]` | the quick-look subset's wrfout variables (default: REFL_10CM, UP_HELI_MAX, U10, V10, T2, Q2, PSFC, RAINNC, RAINC) |
| `--recipe ID\|TOML` | complete recipe from the packaged table or a local TOML, laid out on --region (or --polygon) at --spacing-km; a packaged row given neither uses its declared default region and spacing (hrrr_v4_gsd41: US at 3 km), stated in the output and the receipt |
| `--recipe-table` | recipe registry override; new recipes and aerosol policies are data |
| `--region ID\|GEOJSON` | with --recipe: region row id (e.g. US) or local polygon GeoJSON the recipe is laid out on; requires --spacing-km |
| `--region-table` | region JSON table override; adding a region requires data only |
| `--root-dx KM` | custom root grid spacing in km [0.05, 200]; use with --chain instead of --ladder |
| `--sf-surface-mosaic {0,1}` | Noah land-use tiles on every grid (WRF sf_surface_mosaic); 1 needs a suite whose land surface is Noah |
| `--smoke` | with --recipe: turn on HRRR-Smoke (transported smoke, its radiative feedback, RAVE fires); with 2.9.4 a full-CONUS step on 8 RTX 5090 cards took 3.50 s with it against 0.295 s without (not timed since) |
| `--source SOURCE` | forcing source: when none is named, ERA5 for a past date; for --cycle latest or a date ERA5 has not published yet, HRRR inside its area and GFS elsewhere, on one 3 km grid. Any registered source id or alias -- hrrr, hrrr-prs, gem-gdps, gem-hrdps, gem-rdps, icon-global, icon-global-ml, icon-eu, icon-d2, hrrr-ak, gfs, gfs-pressure, hafs-a, hafs-b, gdas, gefs-v11-flat, gefs-reforecast, gefs-reforecast-weekly, gefs-v11, gefs, aigfs, aigefs, ecmwf-open-data, ecmwf-open-data-0p1, ecmwf-ens, aifs, met-office-global, ukv, earth2, rap-native, hrrr-native, nam218, rap, rap13, rap-native-na, nam, rrfs, rrfs-ens, rrfs-ens-ak, rrfs-ens-hi, rrfs-ens-pr, rrfs-public, era5, era5-l137, 20crv3, 20crv3-cf, earth2-fcn3, earth2-sfno, earth2-pangu, earth2-aurora, earth2-fengwu, earth2-aifs, earth2-fuxi, earth2-stormcast, earth2-atlas, earth2-atlas-si, earth2-aifs2, earth2-aifs-ens, earth2-aifs2-ens, earth2-aurora15, earth2-aurora15-6h, earth2-aurora15-ensemble, earth2-aurora15-ensemble-6h, earth2-gencast-mini, earth2-weathernext2, earth2-weathernext2-model2, earth2-weathernext2-model3, earth2-weathernext2-model4, earth2-weathernext2-mini, earth2-weathernext-cyclones, earth2-weathernext-cyclones-mini, earth2-ucast, earth2-graphcast-operational, earth2-graphcast-small, earth2-stormcast-conus, earth2-atlas-crps, earth2-healda-v2, earth2-aida today, plus hex-global, mapped with --cadence naming the spacing of the history files it will be handed (`woof prep --list-sources` lists the whole registry). It sets the boundary cadence written into the companion namelist.wps, bounds the domain by the source's own grid where that grid is regional, and (era5) declares [case_data]. A source `woof fetch` cannot download still emits the same geometry: one whose registry row declares a local input contract gets a [fetch] table (source, cycle, hours and its staging source_root) with the staging step named beside it, and any other has the acquisition step named in place of the table |
| `--source-parameters KEY=VALUE,...` | values for the parameters the source's published object names carry, as `woof fetch --source-parameters` takes them (HAFS: STORM=<ATCF basin-coded storm id, e.g. 09l>); written into the [fetch] table and the printed fetch command |
| `--spacing-km` | with --recipe: grid spacing in kilometres; required whenever --region or --polygon is given with --recipe |
| `--target-host-memory-json` | selected target host-memory snapshot for an explicit --card or --vram-gib budget; no local RAM sizing |
| `--terrain-smoothing SPEC` | WPS terrain smoothing per domain, in domain order, the last repeating: none, 1-2-1, smth-desmth or smth-desmth_special, each with an optional :PASSES (e.g. none or smth-desmth_special,none); default: WPS's one smth-desmth_special pass |
| `--terrain-smoothing-precision {float64,wps-float32}` | arithmetic of every domain whose terrain smoother is WPS's default smth-desmth_special x1: wps-float32 reproduces geogrid.exe's HGT_M exactly; default float64, WOOF-ArWen's own smoother. Every other smoother always runs WPS's float32 |
| `--tiles {off,auto,on}` | streaming mode (bare --tiles means auto); sizes with the forecast planner using the selected target's GPU and RAM when supplied, otherwise local hardware or an explicit card budget; on forces streaming |
| `--two-way` | each nest writes its result back onto the grid around it every outer step ([experiment] feedback = 1), so a storm the inner grid builds is on the outer map too, with the inner grid's terrain under it. Without it the outer grid never sees the nest |
| `--vram-gib N` | total VRAM in GiB (alternative to --card) |
| `--vtable` | era5: Vtable override (default: the packaged Vtable.ERA5_CDO, copied beside the TOML) |

## `woof domain-fit`

| argument | what it does |
|---|---|
| `template` | ordinary complete experiment TOML |

| option | what it does |
|---|---|
| `--buffer-km` | one polygon buffer, or one per domain in the template's parent-before-child order |
| `--card` | GPU to size for: a tier (12gb/16gb/24gb/32gb), a size ('10gb') or a model with a recorded size ('RTX 3080') |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--hardware-json` | selected node hardware snapshot with measured capacity, available memory and device profile |
| `--hours` | explicit new duration; otherwise preserve template |
| `--out` | new ordinary TOML path |
| `--point` | center LAT,LON; fit largest centered layout |
| `--point-extent-km KM` | largest root extent a --point fit is sized to, on the longer root axis (x); the root keeps its 5:4 shape, so y is 0.8 of it (default 6000); the projection pole, one trip around the globe, the source's coverage and the card still bound it, and an extent below the template's smallest root gets that root |
| `--polygon` | GeoJSON area; preserve its entire footprint |
| `--root-dx KM` | explicit root cell spacing in km; scale the domain tree's spacing while preserving physics, vertical levels and clocks |
| `--source` | input source, required only without [fetch].source |
| `--start-time` | explicit new UTC start; otherwise preserve template |
| `--target-host-memory-json` | selected target host-memory snapshot for an explicit --card or --vram-gib budget |
| `--vram-gib` | target total VRAM capacity in GiB; omit device flags to detect this machine's GPU |
| `--write` | write the reviewed TOML, the fit receipt, and every file its input route reads beside it |

## `woof domain-tiles`

| argument | what it does |
|---|---|
| `template` | ordinary complete experiment TOML |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--mode {auto,on}` | auto streams when needed; on forces planner-selected streaming |
| `--out` | new ordinary TOML path |
| `--write` | create the reviewed TOML, the tile receipt, and every file its input route reads beside it |

## `woof downscale`

`--parent-namelist` (with `--parent-namelist-domain`) is the entire stock-WRF-parent route this command's own summary advertises: without it, only a woof parent run can be downscaled.  `--tiles {on,auto}` and `--child-size` are the only way to stream a `--point`-derived child, because this command authors the child TOML itself and a `[tiles]` table you wrote by hand would be overwritten.  A child builds its own terrain, land use and soil at its own spacing by default; `--parent-terrain` keeps its parent's, interpolated, and `--geog-root` names the WPS_GEOG tree the child is built from.

| argument | what it does |
|---|---|
| `parent [parent ...]` | parent wrfout directory or explicit history files |

| option | what it does |
|---|---|
| `--accept-parent-cadence` | accept the archive's own cadence as the ceiling (prints the 15-min guidance when coarser); mutually exclusive with --max-boundary-interval-seconds |
| `--auto-vram` | measure local total AND free GPU memory and price the child on it, which is what happens without --card or --vram-gib; stops when no card can be read |
| `--card` | size the child for another machine's card (default: measure this one): a tier (12gb/16gb/24gb/32gb), a size ('10gb') or a model with a recorded size ('RTX 3080'), the same spellings `woof domain` accepts; when given, it also bounds the run's [tiles] plan and admission |
| `--child-config` | Child RunConfig TOML (specified=true, nested=false). Experimental [run] rain_mix6_off=true skips sixth-order rain filtering. Off by default. At 320 m it worsened 1 km reflectivity scores in one of two storms. |
| `--child-config-sha256` | require the exact reviewed child configuration bytes |
| `--child-levels SPEC` | give the child its own vertical ladder instead of inheriting the parent's (the LES case: a 100 m child wants the levels, not just the columns). SPEC is N,STRETCH (N levels clustered toward the ground by STRETCH); eta:LIST\|FILE (the full-level eta values, 1.0 first and 0.0 last, as a comma list or a file of them, e.g. one written by `python -m woof.vertical_bands --write`); or bands:NZ,LO:HI:N[:agl][,...] with optional dzbot=M, max_stretch=R, max_dz=M, ground=M and reference=standard\|wrf-base (a band-biased ladder of NZ levels holding at least N levels between LO and HI metres, laid out under the parent's model top, :agl over its median ground under the child). p_top, hybrid_opt and etac stay shared with the parent |
| `--child-size NX[,NY]` | explicit child extent for --point or an explicit --i/--j-parent-start corner |
| `--child-strip I,J,NX,NY,RATIO[,WIDTH]` | save a perimeter strip for an offline child. --met-em writes for active direct nests by default. Use off to disable. Use one-based parent starts and child mass-cell counts, 'namelist' for direct children of d01, or a separate namelist.input path. Repeat for siblings. |
| `--child-surface-from` | child-grid wrfinput/history with land and soil state, or geo_em with child statics and soil state interpolated from the parent |
| `--child-transport {linear,steering,auto}` | Linear by default. Experimental steering follows the wind and auto traces cores through both frames. Both require zero hold. Neither met the default criteria with 15-minute frames at 320 m. |
| `--devices N` | split the child across N cards on the ranked road ([devices] count; experimental, off by default); refused beside --tiles |
| `--dry-run` | validate contracts, derive/print the plan, write the derived TOML, run nothing |
| `--edge-hold KM` | The edge hold follows the parent frame interval by default. Override the child envelope in km, including a value in --child-config. Zero disables the hold. |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--follow {storm,parent,fixed,target}` | step down inside a moving parent and follow: 'storm' keeps the child on the storm (the parent run's storm track, else the moving parent's own centre), 'parent' keeps its place in the moving parent, 'fixed' holds it on the ground, 'target' follows a severe-weather setup (--follow-target). Needs --child-size; --point is where it starts (default: on the storm, else the moving parent's centre) |
| `--follow-boundary-field {dewpoint,theta_e,temperature}` | --follow-target boundary: 2 m dewpoint (dryline, the default), theta-e or temperature (fronts) |
| `--follow-every SECONDS` | how often a following child is re-placed (default 3600, a whole number of the parent's frame interval) |
| `--follow-field NAME` | --follow-target object: the frame field (default REFL_10CM, column maximum; UP_HELI_MAX for rotation) |
| `--follow-path FILE` | --follow-target path: timed points, JSON {"rows":[{"time","lat","lon"}]} or CSV valid_time,lat,lon |
| `--follow-segment LAT,LON,LAT,LON` | --follow-target boundary: the dryline or front as drawn at the start |
| `--follow-target {low,cape-shear,boundary,object,path}` | with --follow target: what the child follows, fixed on the parent's own frames: a surface low, the dominant MLCAPE x 0-6 km shear area, a dryline/front (--follow-segment), a thresholded feature (--follow-field), or the user's own timed path (--follow-path; not a tracker) |
| `--follow-threshold` | the target's threshold (cape-shear index 0.25, boundary 4 K/100 km, object 35 dBZ, low 1 hPa) |
| `--geog-root` | the WPS_GEOG tree the child's own static geography is built from (default: the child config's [static] geog_root, else the staged tree `woof fetch-geog` installs) |
| `--health-interval-seconds` | model seconds between child health lines (CFL, w_max, NaN check; default 60) |
| `--highres-cache` | the folder the child's high-resolution terrain tiles and land-cover rasters are read from and cached in (default: the child config's [static.highres] cache_root, else the engine's per-user cache). A child at 600 m or finer takes land cover and soil at source resolution (CGLC-MODIS-LCZ, SoilGrids) as well as Copernicus terrain, so point this at a cache that already holds the land-cover raster |
| `--hours` | --point run window in hours (default: the full parent archive window) |
| `--i-parent-start` | 1-based west-east parent index of the child's southwest corner (WPS i_parent_start). Required with --child-config. Without --child-config, with --j-parent-start and --child-size, it is the explicit parent origin: the child is derived at exactly this corner (placement, strip matching, terrain). Refused with --point |
| `--icechunk-delete-after-commit` | delete each history frame once the store has committed it, so the disk holds only the export's backlog; the model waits for space when the disk runs low (same as [output] icechunk_delete_after_commit) |
| `--icechunk-store URL` | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |
| `--j-parent-start` | 1-based south-north parent index of the child's southwest corner (WPS j_parent_start). Required with --child-config. Without --child-config, with --i-parent-start and --child-size, it is the explicit parent origin: the child is derived at exactly this corner (placement, strip matching, terrain). Refused with --point |
| `--keep-checkpoints N` | how many complete checkpoint sets the child keeps in --out (default 1, the newest, which a downscale from this child binds to); 0 keeps every set |
| `--lake-state {auto,forcing,glsea,era5-land,era5,acspo-l3s,acspo-l3s-na,observed,stated}` | at the child's start, in place of the choice its config holds (a --point child holds its parent's): where the lakes start from at a cold start: auto (default) requests the analysis of an automatic source that covers the domain's lakes (the NOAA GLERL Great Lakes analysis), forcing keeps the input files' own lake surface and requests nothing, or a source-table row by id |
| `--lake-state-path FILE` | at the child's start, in place of the choice its config holds (a --point child holds its parent's): the acquired CF NetCDF file a --lake-state row reads, for a row with no download address |
| `--les-below-m METRES` | a --point child at or below this spacing runs the LES closure (PBL off, a 3-D closure, isotropic mixing) on top of its suite (default 250 m, the same rule `woof domain` writes on nests; 0 never) |
| `--les-closure {smagorinsky,tke}` | the LES child's 3-D closure: smagorinsky (km_opt 3, default) or tke (km_opt 2) |
| `--max-boundary-interval-seconds` | explicit ceiling on acceptable parent cadence (the scientific cadence contract); mutually exclusive with --accept-parent-cadence |
| `--no-memory-gate` | run a child whose priced peak envelope exceeds this card's free memory anyway, as `woof go --no-memory-gate` does: the envelope is an upper bound and the card's own allocation then decides; a child state too big to build at all is still refused |
| `--out` | create-only output directory for the child run (report.json, wrfout frames, restart); with --restart, the stopped child's own directory |
| `--output-config TOML` | Read [output] formats and icechunk_store from TOML; CLI values override it |
| `--output-format FORMATS` | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |
| `--output-interval-seconds` | --point child history cadence (default: the parent cadence) |
| `--parent-domain` | parent domain id when the directory carries several (e.g. 3 for the innermost archived parent) |
| `--parent-namelist` | stock-WRF namelist.input of the parent run |
| `--parent-namelist-domain` | domain column of --parent-namelist (default 1) |
| `--parent-restart PATH\|latest` | woof restart of the parent run (authoritative physics evidence); 'latest' discovers the newest complete checkpoint set in the parent's own run directory |
| `--parent-strip auto\|off\|FILE` | perimeter strip written by the parent. Use a matching strip if present, off for frames, or an explicit file. With --point, a strip written for the same point at a neighbouring start is taken with its placement, and the run says so. A refusal names each difference with both values. Strips ignore frame hold and transport options. |
| `--parent-terrain` | run the child on its parent's interpolated terrain, land use and soil. By default a child builds its own static geography at its own spacing (terrain, land use, soil; Copernicus 30 m terrain at 1 km or finer, CGLC-MODIS-LCZ land cover and SoilGrids soil at 600 m or finer) and the parent's state is blended and rebalanced onto it as WRF's ndown does |
| `--physics-profile ID\|parent` | the --point child's physics suite, a `woof domain --physics-profile` id, or 'parent' to keep the parent's physics verbatim (default: thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1, the HRRR-shape suite, for a child finer than 4 km; the parent's physics otherwise) |
| `--point LAT,LON` | derive the child around this point instead of --child-config (woof parents only): the start puts the child's centre nearest the point, as WPS centres a domain, a tie rounding to the higher start. Refused with --i-parent-start/--j-parent-start |
| `--preprocess-backend {cuda,cpu,auto}` | where the parent-to-child interpolation runs (default auto: on the card when its priced interpolation fits the card's free memory, else on the CPU; cuda refuses rather than move it; cpu runs it off-GPU) |
| `--ratio` | refinement ratio (child-config placement: required; a derived child: default 3) |
| `--render-products LIST` | which products the child's frames are drawn into <out>/png, each as it is written: a comma-separated list of names, 'standard' (the default: about thirty maps a forecaster opens first), 'all' (every map the files can draw), or 'none' to keep only the frames. The same spelling `woof render --products` and `woof go --products` take |
| `--restart CHECKPOINT\|latest` | continue the stopped child already in --out instead of starting a new one: from 'latest', its newest checkpoint that reads whole, or from one gpuwmrst_d0N_*.npz it wrote there. Repeat the stopped command's own flags; a checkpoint of another child, grid, parent archive or physics is refused. Frames up to the checkpoint are kept, later ones written again, and the forecast is the unbroken run's. The child needs a checkpoint inside its window: it writes one every restart_interval_s of its configuration (inherited from the parent by --point). A following child (--follow) is run again from its start |
| `--scale PRODUCT=MIN:MAX[:STEP]\|PRODUCT=standard` | draw PRODUCT on a fixed colour scale, in the units its colour bar shows: PRODUCT=MIN:MAX (about 20 bands), PRODUCT=MIN:MAX:STEP, or PRODUCT=standard for its standard scale with nothing fitted (all=standard: every product). Repeat for more products, e.g. --scale 2m_temperature=25:55:1. Without it a map whose scale follows its field is held, for the whole run, on the scale its first frame set (<run folder>/colour-scales) |
| `--strip-child-dt SECONDS` | align the strip to an independent child step (decimal or fraction, e.g. 4/3) |
| `--strip-point LAT,LON,NX,NY,RATIO` | save a strip centred like downscale --point with a fixed --child-size |
| `--strip-start-seconds` | start strip output this many seconds after the parent starts |
| `--strip-steps` | write every N parent steps (default fits the remaining forecast in intervals up to 60 s, minimum one step; on a variable clock N counts the configured step) |
| `--tiles {on,auto}` | write [tiles] mode into the config --point derives, so the child integrates out of a pinned host store instead of resident ('on' always, 'auto' when tilestream.autoplan says it does not fit) |
| `--units {auto,us,metric}` | the units of every map: us (F, inches), metric (C, mm, cm of snow), or auto (default): US units for a run in the United States and metric units everywhere else. Wind stays in knots |
| `--until-strip-end` | allow a shorter child run ending at the last complete parent strip snapshot when the requested end is unavailable |
| `--vram-gib` | explicit VRAM capacity for --point sizing; when given, it also bounds the run's [tiles] plan and admission on a larger card |
| `--warm-from CHECKPOINT` | start from the parent as usual, but carry this earlier child's state onto the ground both share (the seam a following child's segments join on); needs --warm-shift |
| `--warm-shift DI,DJ` | this child's placement minus the earlier one's, in child cells |
| `--warm-strip NPZ` | accumulated precipitation for the freshly covered strip of a warm start, per slot |

## `woof downscale-parent`

| argument | what it does |
|---|---|
| `parent_run_dir` | a run directory (or folder of wrfout frames) to read |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--parent-domain` | the domain to read; default: the finest domain the run wrote |

## `woof dual-run`

| option | what it does |
|---|---|
| `--capsule-a CAPSULE` | the first certification capsule |
| `--capsule-b CAPSULE` | the second certification capsule, compared field for field with the first |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--out-report REPORT` | write the comparison document here |

## `woof ducting`

| argument | what it does |
|---|---|
| `PATH [PATH ...]` | run folders (searched recursively) or wrfout files |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--glob` | file-name pattern searched under folders |
| `--max-height` | search ducts up to this height above ground in metres |
| `--out` | directory for the per-frame NetCDF files and ducting_summary.csv |
| `--region` | GeoJSON Polygon/MultiPolygon (lon/lat) limiting the summary region |
| `--sea-only` | summarise sea columns only (LANDMASK < 0.5) |

## `woof earth2`

| option | what it does |
|---|---|
| `--accept-licence LICENCE` | explicitly accept a model row's exact restricted/unresolved weight licence; repeat for multiple licences |
| `--area` | south,west,north,east; without --nest, author a 3 km regional domain |
| `--card` | planning card name or capacity, passed to domain/cyclone-setup |
| `--cycle` | explicit initialization in UTC, YYYY-MM-DDTHH; YYYY-MM-DDTHH:MM with an Earth-2 analysis --ic-source (earth2-healda-v2, earth2-aida) |
| `--diagnose` | diagnostic table rows: derived-ws10m, windgust |
| `--dry-run` | check the job against every refusal the real run applies and write its canonical JobSpec, without fetching or running |
| `--earth2-input` | reuse a completed fetch directory after checking model, cycle, horizon, coverage and artifact hashes; auto placement searches a regional input's area |
| `--ensemble` | number of ensemble members; with --mix it must equal the mix total |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--export {earth2}` | also export the run's history as a 0.25-degree Earth2Studio store (earth2 is the one choice) |
| `--geog-root DIR` | geography tree the regional or nest preparation reads (default: the staged WPS_GEOG tree); a dry run checks the named tree |
| `--hours` | forecast length in hours (default 24) |
| `--ic-analysis DIR` | start from a finished Earth-2 analysis folder (earth2-healda-v2 or earth2-aida) instead of running it; its model and cycle are checked; repeat for each input-history time |
| `--ic-source` | initial conditions: era5, gfs, hrrr, ifs, nnja, earth2-aida, earth2-healda-v2; default: the row's declared initial_condition_source, else era5 |
| `--mix` | parent sources and counts, e.g. source:18,source:18 |
| `--model` | table id or alias |
| `--nest` | inner grid spacing, e.g. 2.5km |
| `--out` | folder for the run's output (default earth2-output) |
| `--spec` | run a saved job specification instead of the job options |
| `--spec-out` | also save the canonical job specification to this file |
| `--storm` | auto, ATCF id or storm name; auto ranks cycle strength within --area or the configured basin |

## `woof earth2-diagnose`

| argument | what it does |
|---|---|
| `[store]` | consumer export, alias of --input |

| option | what it does |
|---|---|
| `--accept-licence LICENCE` | explicitly accept a model row's exact restricted/unresolved weight licence; repeat for multiple licences |
| `--device` | the torch device the diagnostic model runs on (default cuda) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--for` | comma-separated consumer rows |
| `--input` | the Earth2Studio export to read (the same as STORE) |
| `--model` | derived-ws10m, windgust |
| `--out` | folder for the diagnostic's request, diagnostic.nc and runner log |

## `woof energy`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof energy deploy`

Takes no options of its own.

## `woof energy deploy render`

| option | what it does |
|---|---|
| `--backend {aws-batch,gcp-batch,k8s,slurm}` | aws-batch: compute environment, queue, job definition and array job; gcp-batch: Batch job JSON; k8s: Indexed Job YAML; slurm: sbatch array |
| `--config DEPLOY.toml` | deployment configuration (TOML or .json); the flags below override its top-level keys |
| `--geog-url URL` | WPS_GEOG tree the container syncs to local scratch at start (WOOF_GEOG_URL) |
| `--gpus-per-worker` | GPUs each worker is given (default: the machine's on AWS and GCP; required for k8s and slurm) |
| `--highres-cache-url URL` | high-resolution static cache synced the same way (WOOF_HIGHRES_CACHE_URL) |
| `--image IMAGE:TAG` | worker container image, pinned by tag or digest |
| `--mps` | workers run CUDA MPS for their packed slots (needs --slots-per-gpu above 1 or auto) |
| `--name` | deployment name (lower-case, 40 characters at most; prefixes every cloud resource) |
| `--no-mps` | no CUDA MPS (overrides the configuration) |
| `--on-demand` | run on on-demand / standard capacity |
| `--output, -o DIR` | directory to write the files and deploy.json (woof-energy.deploy.v1) into |
| `--output-url URL` | Icechunk output repository passed to every worker as WOOF_ENERGY_OUTPUT_URL |
| `--parallelism` | workers running at once (default all) |
| `--queue URL` | job queue the workers drain (s3://, gs:// or file://) |
| `--slots-per-gpu N\|auto` | jobs each worker packs per GPU (woof energy worker --slots-per-gpu; default 1) |
| `--spot` | run on spot / preemptible capacity |
| `--strict` | refuse instead of writing REPLACE_ME_ placeholders for missing account identifiers |
| `--tier NAME` | render the configuration's [tiers.NAME] table: its keys replace the top-level ones and its section tables merge into theirs (one file, several fleets; a file with tiers needs one) |
| `--workers` | number of workers (array size / task count / completions) |

## `woof energy estimate`

| option | what it does |
|---|---|
| `--cache-read-mbps MB/S` | one job's read rate from a same-region cache (default 400) |
| `--chain-m DX,DX,...` | refinement chain in metres, coarsest first, ending at the leaf (default: leaf x 5, then the leaf) |
| `--chunk-mib` | compressed chunk size for the PUT count (default 8) |
| `--clusters N` | summary mode: number of clusters (with --footprint-km2) |
| `--compression-ratio` | stored/raw bytes of the Icechunk store (default 0.35, an assumption) |
| `--cover-factor` | leaf-cover km2 per km2 of farm footprint (default 2.0) |
| `--deadline-days` | also report the instances needed to finish in this many days |
| `--footprint-km2 A` | summary mode: total farm footprint over all clusters, km2 |
| `--forcing-cache-days DAYS` | days a cycle stays in the cache (default 7) |
| `--forcing-gb-per-cycle GB` | one cycle's download instead of the measured per-object sizes |
| `--forcing-objects-per-cycle N` | objects (GET/PUT requests) per cycle |
| `--forcing-source SOURCE` | boundary source a cycle's download is sized for (default met-office-global) |
| `--hub-heights` | hub heights a windfarm frame carries (default: the --job's, else 6, the hub diagnostic's default) |
| `--instance PROVIDER[:INSTANCE]` | price only this offer (repeatable; e.g. aws:p5.48xlarge, gcp:a3-highgpu-8g, or aws for every AWS row; default: every row) |
| `--instances` | instances of each offer running at once, for the wall clock (default 1) |
| `--job JOB.json` | hindcast job document: segments, segment hours and spin-up when present (flags override) |
| `--leaf-dx-m` | leaf spacing for synthesised clusters (default: the job's, else 300); with --partition it must match the clusters' own spacing or is refused |
| `--market {both,on-demand,spot}` | price on-demand, spot or both (default both) |
| `--mps` | with --slots-per-gpu: price CUDA MPS (concurrent kernels lift the occupancy knee); without it only startup/output overlap |
| `--no-forcing` | leave the forcing section out |
| `--nz` | leaf model levels (default: the job's, else 49, the hindcast's wind-energy column) |
| `--output, -o ESTIMATE.json` | also write the woof-energy.cost-estimate.v1 JSON here (stdout always carries it) |
| `--packing-efficiency` | fraction of paid GPU time a job holds the card at all: parents waited on, staging, batch tails (default 0.85) |
| `--parent-nz` | parent model levels (default 49) |
| `--partition PARTITION.json` | partition document with a 'clusters' list |
| `--plan PLAN.json` | woof-energy.plan.v1 (wrf-tiles or wrf-nests) priced as one segment |
| `--prices PRICES.json` | woof-energy.cloud-prices.v1 table (default: the dated table shipped in woof/data/energy) |
| `--publisher-egress-usd-per-gb USD` | what the publisher charges per GB (default 0: public open data) |
| `--publisher-mbps MB/S` | one job's download rate from the publisher (default 100) |
| `--segment-hours` | hours per segment including spin-up (default: the job's, the plan's hours, else 9: one run per 00/06/12/18 UTC init) |
| `--segments` | segments to run (default: the job's, else enough to store one year: 1460 at the 9 h / 3 h default) |
| `--slots-per-gpu N\|auto` | price N jobs sharing each card, as `woof energy worker --slots-per-gpu` runs them (copies bounded by card memory; auto = up to 8); small domains gain, card-filling ones do not (default 1) |
| `--spinup-hours` | spin-up hours per segment not stored (default: the job's, else 3) |
| `--store-preset {full,energy,windfarm}` | fields stored per leaf frame: full (all variables), energy (3-D site-forecast volumes) or windfarm (2-D planes and hub-height planes only); default the --job's leaf output preset, else full |

## `woof energy extract`

| argument | what it does |
|---|---|
| `PLAN.json` | woof-energy.plan.v1 document whose runs finished |

| option | what it does |
|---|---|
| `--format {netcdf,zarr,icechunk,csv}` | output format (default netcdf) |
| `--heights-m` | override the sites document's heights |
| `--icechunk-group GROUP` | group inside the repository (region default: forecast) |
| `--icechunk-mode {replace,region}` | replace: rewrite the repository with this forecast (default); region: write this job's times and sites into a store made by `woof energy icechunk init`, beside concurrent jobs |
| `--job-id ID` | job identifier recorded in the commit metadata |
| `--output, -o PATH` | output file or store; --format icechunk also takes s3://, gs://, file:// and memory:// URLs |
| `--sites SITES.json` | sites document (default: the one the plan names) |
| `--vars NAME[,NAME]` | forecast.v1 variables to write (default all the runs can supply) |

## `woof energy fetch`

| option | what it does |
|---|---|
| `--bbox W,S,E,N` | area to fetch, degrees west,south,east,north (write --bbox=-3.4,51.6,-3.0,51.8 when west is negative) |
| `--endpoint URL` | Overpass interpreter URL to ask first (default: the built-in mirror ladder) |
| `--kinds` | asset kinds to fetch (comma list; default line,cable,substation,plant,generator) |
| `--min-voltage-kv` | drop lines, cables and substations below this voltage (assets with no voltage tag are kept) |
| `--offline` | use only cached responses; refuse if any tile is missing |
| `--output, -o ASSETS.geojson` | where to write the woof-energy.assets.v1 document |
| `--polygon FILE.geojson` | area to fetch as a GeoJSON Polygon/MultiPolygon |
| `--refresh` | revalidate cached Overpass responses |
| `--timeout-s` | server-side Overpass timeout per tile (default 180) |

## `woof energy hindcast`

Takes no options of its own.

## `woof energy hindcast estimate`

| option | what it does |
|---|---|
| `--cache-read-mbps MB/S` | one job's read rate from a same-region cache (default 400) |
| `--chain-m DX,DX,...` | refinement chain in metres, coarsest first, ending at the leaf (default: leaf x 5, then the leaf) |
| `--chunk-mib` | compressed chunk size for the PUT count (default 8) |
| `--clusters N` | summary mode: number of clusters (with --footprint-km2) |
| `--compression-ratio` | stored/raw bytes of the Icechunk store (default 0.35, an assumption) |
| `--cover-factor` | leaf-cover km2 per km2 of farm footprint (default 2.0) |
| `--deadline-days` | also report the instances needed to finish in this many days |
| `--footprint-km2 A` | summary mode: total farm footprint over all clusters, km2 |
| `--forcing-cache-days DAYS` | days a cycle stays in the cache (default 7) |
| `--forcing-gb-per-cycle GB` | one cycle's download instead of the measured per-object sizes |
| `--forcing-objects-per-cycle N` | objects (GET/PUT requests) per cycle |
| `--forcing-source SOURCE` | boundary source a cycle's download is sized for (default met-office-global) |
| `--hub-heights` | hub heights a windfarm frame carries (default: the --job's, else 6, the hub diagnostic's default) |
| `--instance PROVIDER[:INSTANCE]` | price only this offer (repeatable; e.g. aws:p5.48xlarge, gcp:a3-highgpu-8g, or aws for every AWS row; default: every row) |
| `--instances` | instances of each offer running at once, for the wall clock (default 1) |
| `--job JOB.json` | hindcast job document: segments, segment hours and spin-up when present (flags override) |
| `--leaf-dx-m` | leaf spacing for synthesised clusters (default: the job's, else 300); with --partition it must match the clusters' own spacing or is refused |
| `--market {both,on-demand,spot}` | price on-demand, spot or both (default both) |
| `--mps` | with --slots-per-gpu: price CUDA MPS (concurrent kernels lift the occupancy knee); without it only startup/output overlap |
| `--no-forcing` | leave the forcing section out |
| `--nz` | leaf model levels (default: the job's, else 49, the hindcast's wind-energy column) |
| `--output, -o ESTIMATE.json` | also write the woof-energy.cost-estimate.v1 JSON here (stdout always carries it) |
| `--packing-efficiency` | fraction of paid GPU time a job holds the card at all: parents waited on, staging, batch tails (default 0.85) |
| `--parent-nz` | parent model levels (default 49) |
| `--partition PARTITION.json` | partition document with a 'clusters' list |
| `--plan PLAN.json` | woof-energy.plan.v1 (wrf-tiles or wrf-nests) priced as one segment |
| `--prices PRICES.json` | woof-energy.cloud-prices.v1 table (default: the dated table shipped in woof/data/energy) |
| `--publisher-egress-usd-per-gb USD` | what the publisher charges per GB (default 0: public open data) |
| `--publisher-mbps MB/S` | one job's download rate from the publisher (default 100) |
| `--segment-hours` | hours per segment including spin-up (default: the job's, the plan's hours, else 9: one run per 00/06/12/18 UTC init) |
| `--segments` | segments to run (default: the job's, else enough to store one year: 1460 at the 9 h / 3 h default) |
| `--slots-per-gpu N\|auto` | price N jobs sharing each card, as `woof energy worker --slots-per-gpu` runs them (copies bounded by card memory; auto = up to 8); small domains gain, card-filling ones do not (default 1) |
| `--spinup-hours` | spin-up hours per segment not stored (default: the job's, else 3) |
| `--store-preset {full,energy,windfarm}` | fields stored per leaf frame: full (all variables), energy (3-D site-forecast volumes) or windfarm (2-D planes and hub-height planes only); default the --job's leaf output preset, else full |

## `woof energy hindcast materialize`

| argument | what it does |
|---|---|
| `JOB` | job.json, its directory, or a job id with --dir |

| option | what it does |
|---|---|
| `--dir DIR` | hindcast directory a bare job id is in |
| `--force` | re-plan (earlier plan moved aside) |

## `woof energy hindcast mirror`

| argument | what it does |
|---|---|
| `JOB` | job.json, its directory, or a job id with --dir |

| option | what it does |
|---|---|
| `--dir DIR` | hindcast directory a bare job id is in |
| `--fetcher MODULE:CALLABLE` | transport for an inline prefetch (default: woof fetch) |
| `--no-prefetch` | do not run a missing cache entry's prefetch inline |

## `woof energy hindcast optimize`

| option | what it does |
|---|---|
| `--corridor-km` | corridor half-width around each site |
| `--deadline-days` | wall-clock days the campaign must finish in |
| `--instance PROVIDER[:INSTANCE]` | offers to rank (repeatable; aws or gcp for a provider's rows; default: every row) |
| `--keep-hours H[,H]` | kept hours per run, multiples of the 6-hourly cycle (default 6: one run per init) |
| `--leaf-dx-m DX[,DX]` | leaf spacings, each 100 to 300 m (default 300,250,200) |
| `--linkage-km` | single-linkage distance for the re-cut |
| `--max-extent-km` | bisect re-cut clusters wider than this |
| `--max-instances` | most instances of one offer that can run at once (spot capacity); rows needing more are not ranked |
| `--max-sites` | bisect re-cut clusters with more sites |
| `--no-repartition` | price --partition as cut: its spacing only, cards with at least the memory it was sized for |
| `--nz N[,N]` | level counts; each must give a lean wind-energy column, 49 or more with the preset (default 49,60,70) |
| `--output, -o OPTIMIZE.json` | also write the woof-energy.cost-optimize.v1 JSON here |
| `--packing-efficiency` | fraction of paid GPU time doing work (default 0.85) |
| `--partition PARTITION.json` | partition whose sites and parameters are re-partitioned per card and spacing (or priced as cut with --no-repartition) |
| `--partition-dir DIR` | keep (and reuse) each re-cut partition here, so the chosen one can be planned |
| `--period-days` | days of reanalysis to store (default 365) |
| `--prices PRICES.json` | woof-energy.cloud-prices.v1 table (default: the dated table shipped in woof/data/energy) |
| `--rank-market {spot,on-demand}` | market ranked on (default spot; the other is reported) |
| `--sites SITES.json` | sites document, re-partitioned per card memory and leaf spacing |
| `--spinup-hours H[,H]` | spin-up hours per run (default 3, the hindcast's; e.g. 0,1,2,3 to rank them) |
| `--store-preset {full,energy,windfarm}` | fields stored per leaf frame (default windfarm, the hindcast's default leaf output: 2-D and six hub-height planes only) |
| `--top` | rows to keep and print (default 10) |

## `woof energy hindcast plan`

| option | what it does |
|---|---|
| `--card` | size each domain for this GPU tier |
| `--cluster-id` | name of the single --sites cluster (default: the sites file's stem) |
| `--clusters ID[,ID]` | only these partition clusters |
| `--corridor-km` | corridor half-width (default 2) |
| `--cycle-hour` | UTC hour runs start from (default 0) |
| `--dry-run` | print the manifest and an example job; write nothing |
| `--dx-m` | leaf spacing, 100 to 300 m (default: the cluster's, else 300, the cheapest) |
| `--end YYYY-MM-DD[THH]` | exclusive bound on segment run starts |
| `--forcing-cache URL` | fetch each (source, cycle) once into this shared cache (s3://, gs://, file:// or a path) and have every job of the cycle mirror from it: adds prefetch jobs the forecast jobs depend on (docs/energy-hindcast/forcing-cache.md) |
| `--gridded-url TEMPLATE` | gridded store per cluster leaf |
| `--leaf-history-interval-s` | leaf history cadence (default 900; finer such as 300 allowed) |
| `--leaf-output-preset {windfarm,energy,full}` | history preset of every leaf domain (default windfarm: only 2-D wind-farm planes, hub-height wind and scalars at the sites' heights; energy and full keep their 3-D volumes) |
| `--max-domains` | refuse plans with more high-resolution domains |
| `--nz` | model levels of the wind-energy column every domain carries (default 49: the smallest with >= 8 layers below 250 m and no layer deeper than 1000 m) |
| `--outdir, -o DIR` | hindcast directory (manifest, jobs, clusters) |
| `--output-root URL` | root of the output stores, e.g. s3://bucket/x (default: icechunk/ in the hindcast directory) |
| `--p-top-pa` | model top the source must reach and the plan must carry (default 5500 Pa, 19.97 km; above 20 km is refused) |
| `--parent-dx-m` | outer parent spacing (default: the cluster chain's, else the planner's) |
| `--parent-history-interval-s` | wrf-nests parent cadence (default 3600) |
| `--partition PARTITION.json` | woof-energy.partition.v1 document: one job chain per cluster |
| `--resume` | merge into an existing manifest, keeping statuses |
| `--segment-hours` | run length of every segment (default 9: one forecast per 00/06/12/18 UTC global init, its hours 3-9 stitched into one continuous analysis) |
| `--sites SITES.json` | sites document planned as one cluster (or the sites a --partition refers to) |
| `--sites-url TEMPLATE` | site-series store per cluster |
| `--source` | one source for every segment (default: chosen per segment by the source selector) |
| `--source-priority SRC[,SRC]` | preference order handed to the selector |
| `--spinup-hours` | leading hours discarded as spin-up (default 3, refused when another --segment-hours would then keep a window off the 6-hourly cycle); each segment keeps segment - spinup hours |
| `--start YYYY-MM-DD[THH]` | first segment's day (its run starts at --cycle-hour) |
| `--topology {wrf-nests,wrf-tiles}` | planner for clusters that do not name one (default wrf-nests) |
| `--vram-gib` | size each domain for this many GiB |

## `woof energy hindcast prefetch`

| argument | what it does |
|---|---|
| `DIR` | hindcast directory |

| option | what it does |
|---|---|
| `--cycle YYYY-MM-DDTHH` | only this cycle (repeatable) |
| `--dry-run` | print each fetch, its cache entry and its measured download size; fetch nothing |
| `--fetcher MODULE:CALLABLE` | transport called as fetcher(request, out) (default: woof fetch) |
| `--force` | also run prefetch jobs the manifest calls complete (the cache is checked; nothing complete is fetched again) |
| `--job ID` | only this prefetch job (repeatable) |
| `--refetch` | fetch and publish again even when the cache entry is complete |
| `--source` | only this source (repeatable) |

## `woof energy hindcast run-local`

| argument | what it does |
|---|---|
| `JOB` | job.json, its directory, or a job id with --dir |

| option | what it does |
|---|---|
| `--dir DIR` | hindcast directory a bare job id is in |
| `--dry-run` | materialize and print woof energy run's argv |
| `--fetcher MODULE:CALLABLE` | prefetch transport called as fetcher(request, out) (default: woof fetch) |
| `--force` | run a job the manifest calls complete |
| `--no-extract` | skip extracting the kept window at the sites |
| `--no-forcing-cache` | do not mirror the job's forcing from its cache; the run fetches everything itself |
| `--resume` | pass --resume to woof energy run |
| `--writer MODULE:CALLABLE` | callable handed the kept-window forecast and targets (e.g. the Icechunk writer) |

## `woof energy hindcast status`

| argument | what it does |
|---|---|
| `DIR` | hindcast directory |

| option | what it does |
|---|---|
| `--cluster` | only this cluster |
| `--jobs` | list every job |
| `--status {pending,materialized,running,complete,failed}` | list the jobs in this state |

## `woof energy icechunk`

Takes no options of its own.

## `woof energy icechunk init`

| argument | what it does |
|---|---|
| `REPO` | s3://bucket/prefix, gs://bucket/prefix, file:///path, memory://name or a local path |

| option | what it does |
|---|---|
| `--allow-http` | allow a plain-HTTP S3 endpoint |
| `--anonymous` | no credentials (public buckets) |
| `--branch` | branch (default main) |
| `--end YYYY-MM-DDTHH:MM` | last valid time, UTC (inclusive) |
| `--endpoint-url URL` | S3-compatible endpoint, e.g. MinIO (default: AWS_ENDPOINT_URL_S3, AWS_ENDPOINT_URL) |
| `--group` | group inside the repository (default forecast) |
| `--heights-m` | override the sites document's heights |
| `--interval` | time step: seconds, or with s/min/h (default 15min) |
| `--job-id ID` | identifier recorded in the commit metadata |
| `--region` | S3 region (default: AWS_REGION, AWS_DEFAULT_REGION) |
| `--site-chunk` | sites per chunk (default 64) |
| `--sites SITES.json` | woof-energy.sites.v1 document (site order) |
| `--start YYYY-MM-DDTHH:MM` | first valid time, UTC |
| `--time-chunk` | steps per time chunk (default one day) |
| `--vars NAME[,NAME]` | forecast.v1 variables to allocate (default all) |
| `--zstd-clevel` | Blosc zstd level (default 5) |

## `woof energy icechunk verify`

| argument | what it does |
|---|---|
| `REPO` | repository URL or path |

| option | what it does |
|---|---|
| `--allow-http` | allow a plain-HTTP S3 endpoint |
| `--anonymous` | no credentials (public buckets) |
| `--branch` | branch (default main) |
| `--endpoint-url URL` | S3-compatible endpoint, e.g. MinIO (default: AWS_ENDPOINT_URL_S3, AWS_ENDPOINT_URL) |
| `--group` | report only this group |
| `--no-coverage` | skip reading the written masks |
| `--region` | S3 region (default: AWS_REGION, AWS_DEFAULT_REGION) |

## `woof energy import`

| argument | what it does |
|---|---|
| `SRC [SRC ...]` | input files (PyPSA-Eur CSV directory or files, REPD CSV, GeoJSON, CSV, USWTDB CSV/JSON, GEM xlsx/CSV, EMODnet GeoJSON, OSM .osm.pbf) |

| option | what it does |
|---|---|
| `--format {pypsa-eur,repd,geojson,csv,uswtdb,gem,emodnet,osm-pbf}` | input format |
| `--id-col` | CSV identifier column (--format csv) |
| `--kind {line,minor_line,cable,substation,plant,generator,tower}` | asset kind for every row (--format csv/geojson when the input does not say) |
| `--lat-col` | CSV latitude column (--format csv) |
| `--lon-col` | CSV longitude column (--format csv) |
| `--merge ASSETS.geojson` | existing assets document to merge into (duplicates by source reference and proximity are dropped) |
| `--osm-index IDX` | pyosmium node-location index for --format osm-pbf (default flex_mem; sparse_file_array,FILE for the planet) |
| `--output, -o ASSETS.geojson` | where to write the woof-energy.assets.v1 document |
| `--status` | development statuses to keep (comma list; default operating for uswtdb/gem/emodnet/osm-pbf, no filter for repd; other formats refuse it) |

## `woof energy inventory`

Takes no options of its own.

## `woof energy inventory download`

| option | what it does |
|---|---|
| `--dataset {uswtdb,emodnet,gem,osm}` | uswtdb (API JSON) or emodnet (WFS GeoJSON); gem and osm print where to get them |
| `--output, -o FILE` | where to save the download |
| `--timeout-s` | network timeout (default 300) |

## `woof energy inventory merge`

| argument | what it does |
|---|---|
| `ASSETS.geojson [ASSETS.geojson ...]` | woof-energy.assets.v1 documents to merge |

| option | what it does |
|---|---|
| `--capacity-tolerance` | relative capacity difference still agreeing (default 0.25) |
| `--keep-non-wind` | pass non-wind assets through unmatched instead of dropping them |
| `--name-floor` | name similarity below which names disagree (default 0.3) |
| `--name-threshold` | name similarity that counts as agreement (default 0.7) |
| `--output, -o ASSETS.geojson` | where to write the merged woof-energy.assets.v1 document |
| `--plant-link-m` | link turbines to a plant this far away when the project names agree (default 10000) |
| `--plant-link-near-m` | link unnamed turbines to a plant this close (default 2000) |
| `--plant-match-m` | plants this close match when their names agree (default 5000) |
| `--plant-near-m` | plants this close match unless name or capacity disagree (default 1000) |
| `--prefer SRC[,SRC]` | source order for each duplicate cluster's winner (default osm,uswtdb,emodnet,repd,gem) |
| `--status` | development statuses to keep (comma list; default operating) |
| `--turbine-coverage` | fraction of plant capacity linked turbines must cover for the plant to be turbine-level (default 0.8) |
| `--turbine-match-m` | turbines of two sources this close are one (default 50) |

## `woof energy partition`

| argument | what it does |
|---|---|
| `SITES.json` | woof-energy.sites.v1 document |

| option | what it does |
|---|---|
| `--card` | size for this GPU tier or model (no local probe); default 24gb |
| `--corridor-km` | half-width of the high-resolution corridor around each site (default 2) |
| `--hardware-json FILE.json` | size for a selected target hardware snapshot's measured GPU capacity (no local probe) |
| `--leaf-dx-m` | leaf grid spacing, 100 to 300 m (default 300, the cheapest; finer on request) |
| `--linkage-km` | single-linkage distance: sites closer than this share a cluster (default 30) |
| `--max-extent-km` | bisect clusters wider than this (default 250) |
| `--max-sites` | bisect clusters with more sites than this (default 20000) |
| `--nz` | leaf vertical levels the tile sizes are estimated at (default: the tile planner's ladder) |
| `--output, -o PARTITION.json` | where to write the woof-energy.partition.v1 document |
| `--topology {auto,wrf-tiles,wrf-nests}` | planner every cluster is recommended for (auto: wrf-nests for a single small farm, else wrf-tiles) |
| `--vram-gib` | size for this many GiB (no local probe) |

## `woof energy plan`

| argument | what it does |
|---|---|
| `SITES.json` | woof-energy.sites.v1 document |

| option | what it does |
|---|---|
| `--card` | size each domain for this GPU tier |
| `--corridor-km` | half-width of the high-resolution corridor around each site (default 2) |
| `--dx-m` | target grid spacing over the sites (default 100) |
| `--dzbot M` | lowest layer depth for WRF compute_eta (default 12) |
| `--dzstretch-s X` | surface stretch factor for WRF compute_eta (default 1.15) |
| `--dzstretch-u X` | upper stretch factor for WRF compute_eta (default 1.1) |
| `--eta-levels LIST\|FILE` | explicit full eta levels, 1 -> 0 strictly decreasing (comma list or file); excludes the --dz* controls |
| `--hex-density {raster,polygons}` | with --hex-experimental-dt: hand the mesh generator a density raster built from the sites (raster, the default) or the planner's corridor polygon rows (polygons) |
| `--hex-experimental-dt` | EXPERIMENTAL: lift the hex-swath spacing floor (about 819 m) by planning on an unanchored sub-5 s timestep (Courant, clock and radiation checks still apply) and emit the full chain: mesh, statics, vertical, cull, met, init, boundaries and an LES forecast. Every output is labelled experimental-unanchored |
| `--hex-forcing-wrfout GLOB` | with --hex-experimental-dt: force the hex corridor from this WRF parent run's wrfout files instead of --source |
| `--hours` | forecast length in hours (default 24) |
| `--max-domains` | refuse plans with more high-resolution domains |
| `--max-dz M` | deepest layer for WRF compute_eta (default 1000) |
| `--nz` | vertical levels (default: the planner's ladder; hex-swath: 55, or 3..80 priced at that column; with a wind-energy column flag: 70, the whole column's count) |
| `--outdir, -o DIR` | directory for plan.json and emitted configs |
| `--p-top-pa PA` | model top pressure in Pa (default 5500, ~19.97 km); refused above 20 km in the standard atmosphere (below 5475 Pa) or above the source's reach |
| `--parent-dx-m` | outer parent grid spacing (default: chosen by the planner) |
| `--source` | initial/boundary condition source (default: the one woof domain emits); auto (wrf-tiles, wrf-nests) picks the first source of --source-priority that covers the sites, holds the --start cycle and reaches --hours, and writes the woof-energy.source-choice.v1 receipt |
| `--source-priority SRC[,SRC]` | with --source auto: candidate sources, best first (default hrrr-native,hrrr,rap,met-office-global,ecmwf-open-data,gfs,era5) |
| `--start YYYY-MM-DDTHH` | forecast start, UTC (default: the most recent 00/06/12/18 cycle) |
| `--topology {wrf-nests,wrf-tiles,hex-swath}` | wrf-nests: sibling nests in one run; wrf-tiles: one parent run plus offline child tiles (no count limit); hex-swath: MPAS corridor mesh |
| `--vram-gib` | size each domain for this many GiB |

## `woof energy plan-cluster`

| argument | what it does |
|---|---|
| `PARTITION.json` | woof-energy.partition.v1 document |

| option | what it does |
|---|---|
| `--card` | size for this GPU tier or model (no local probe); default: the card the partition was sized for |
| `--cluster ID` | cluster_id to plan |
| `--corridor-km` | corridor half-width (default: the partition's) |
| `--dry-run` | write the cluster's sites.json and print the planner call without planning |
| `--dx-m` | leaf grid spacing (default: the cluster's) |
| `--hardware-json FILE.json` | size for a selected target hardware snapshot's measured GPU capacity (no local probe) |
| `--hours` | run length in hours (default 24) |
| `--max-domains` | refuse plans with more high-resolution domains |
| `--nz` | vertical levels (default: the planner's ladder) |
| `--outdir, -o DIR` | directory for sites.json, plan.json and emitted configs |
| `--parent-dx-m` | outer parent grid spacing (default: chosen by the planner) |
| `--source` | initial/boundary condition source (default: the one woof domain emits) |
| `--start YYYY-MM-DDTHH` | run start, UTC (default: the planner's) |
| `--topology {wrf-tiles,wrf-nests}` | planner to use (default: the cluster's recommendation) |
| `--vram-gib` | size for this many GiB (no local probe) |

## `woof energy power`

| argument | what it does |
|---|---|
| `FORECAST.nc` | woof-energy.forecast.v1 netCDF file |

| option | what it does |
|---|---|
| `--assets ASSETS.geojson` | the woof-energy.assets.v1 document the sites came from: turbine models, rotors and plant membership (without it every turbine is generic and its own plant) |
| `--availability` | availability factor in (0, 1] (default 1) |
| `--electrical-losses` | electrical loss fraction, 0 to 0.5 (default 0.02) |
| `--gust-shutdown` | also stop turbines when the forecast gust exceeds the gust limit |
| `--gust-var NAME` | (time, site) gust variable in the forecast file (implies --gust-shutdown; default: the first of wind_speed_of_gust, wind_gust, gust, wind_gust_10m) |
| `--hub-only` | always use hub-height wind, never the rotor-equivalent wind speed |
| `--icing-loss FILE.nc[:VAR]` | netCDF with a (time, site) icing loss fraction on the forecast's axes (default variable icing_loss_fraction) |
| `--library FILE.json` | turbine library replacing the built-in one (woof-energy.turbine-library.v1) |
| `--matches MATCHES.json` | also write the per-turbine curve matches (woof-energy.turbine-matches.v1) |
| `--output, -o POWER.nc` | where to write the woof-energy.power.v1 netCDF |
| `--per-turbine` | also write (time, turbine) power and wind series |
| `--wake-model {jensen,bastankhah,none}` | wake model for plants with a turbine layout (default jensen) |

## `woof energy queue`

Takes no options of its own.

## `woof energy queue init`

| argument | what it does |
|---|---|
| `QUEUE_URL` | file:///abs/dir, s3://bucket/prefix or gs://bucket/prefix |

| option | what it does |
|---|---|
| `--backoff-base-s` | wait after the first failure, doubling per failure (default 60) |
| `--backoff-max-s` | backoff ceiling (default 3600) |
| `--heartbeat-s` | lease renewal interval, at most half of --lease-s (default min(120, lease/4)) |
| `--lease-s` | lease length; a worker silent this long loses its job (default 900) |
| `--max-attempts` | charged failures before a job is dead (default 3) |

## `woof energy queue push`

| argument | what it does |
|---|---|
| `QUEUE_URL` | file:///abs/dir, s3://bucket/prefix or gs://bucket/prefix |
| `JOB [JOB ...]` | job JSON files, or directories of *.json |

| option | what it does |
|---|---|
| `--schema` | job document schema to accept (default woof-energy.hindcast-job.v1) |

## `woof energy queue requeue`

| argument | what it does |
|---|---|
| `QUEUE_URL` | file:///abs/dir, s3://bucket/prefix or gs://bucket/prefix |

| option | what it does |
|---|---|
| `--all-dead` | requeue every dead job |
| `--job ID` | job id to requeue (repeatable) |

## `woof energy queue status`

| argument | what it does |
|---|---|
| `QUEUE_URL` | file:///abs/dir, s3://bucket/prefix or gs://bucket/prefix |

| option | what it does |
|---|---|
| `--jobs` | list every job with its state and lease |

## `woof energy rating`

| argument | what it does |
|---|---|
| `FORECAST.nc` | woof-energy.forecast.v1 netCDF file |

| option | what it does |
|---|---|
| `--conductor` | conductor name from the table, or auto (by line voltage; default) |
| `--conductor-table FILE.json` | conductor table replacing the built-in one |
| `--output, -o PRODUCTS.nc` | where to write the products netCDF |
| `--power-curve NAME` | generic power curve from power_curves.json for wind-power, wind-resource and ramps (generic_iec_class_i, generic_iec_class_ii, generic_iec_class_iii, generic_offshore; default the table's default, class II) |
| `--products` | products to compute (comma list of dlr,icing,wind-power,pv-power,turbine-icing,wind-resource,ramps; default dlr,icing,wind-power,pv-power,turbine-icing) |
| `--ramp-threshold FRACTION` | ramps: change, as a fraction of capacity, that makes a ramp (default 0.2) |
| `--ramp-windows LIST` | ramps: threshold windows, e.g. 15m,1h,4h (default) or 5m:0.1,1h:0.3 with per-window thresholds |
| `--rotor-diameter-m M` | wind-resource/ramps: rotor diameter for sites without rotor_diameter_m (default: the hub height) |
| `--sda-tolerance FRACTION` | ramps: swinging-door tolerance, fraction of capacity (default 0.05) |
| `--ti-window-min MIN` | wind-resource: trailing window of the resolved turbulence intensity (default 10) |

## `woof energy run`

| argument | what it does |
|---|---|
| `PLAN.json` | woof-energy.plan.v1 document |

| option | what it does |
|---|---|
| `--dry-run` | print the commands without running them |
| `--only ID[,ID]` | run only these domain_ids (their parents must already have run) |
| `--resume` | skip domains whose run manifest says complete |

## `woof energy sites`

| argument | what it does |
|---|---|
| `ASSETS.geojson` | woof-energy.assets.v1 document |

| option | what it does |
|---|---|
| `--heights-m` | heights above ground to sample every site at (comma list; default 10,30,100); turbine hub heights are added |
| `--hub-height-step-m M` | round the turbine hub heights added to the output heights to this step (default 10; 0 keeps them to 0.1 m); each site keeps its exact hub height |
| `--include-towers` | add a site at every power=tower node |
| `--kinds` | asset kinds to keep (comma list; default all) |
| `--min-voltage-kv` | drop lines and substations below this voltage |
| `--output, -o SITES.json` | where to write the woof-energy.sites.v1 document |
| `--pv-grid-m` | sample solar farm polygons on a grid of this spacing (default: one site at the centroid) |
| `--region FILE.geojson` | keep only sites inside this Polygon/MultiPolygon |
| `--spacing-m` | sample spacing along lines and cables (default 100) |

## `woof energy worker`

| argument | what it does |
|---|---|
| `[QUEUE_URL]` | file:///abs/dir, s3://bucket/prefix or gs://bucket/prefix |

| option | what it does |
|---|---|
| `--default-job-mem-gib GIB` | price of a job with no resources.gpu_mem_gib (default: the whole card, so it runs alone) |
| `--exit-when-empty` | exit once every job is done or dead |
| `--fake-gpus N` | testing: N stand-in GPU identities, no device read (set WOOF_GPU_LOCK_ROOT) |
| `--gpu-mem-gib GIB` | admission budget per card (default: NVML memory.total; required with --fake-gpus) |
| `--gpus all\|N\|UUID[,UUID]` | GPUs to run on: all (default), the first N, or UUIDs |
| `--kernel-cache shared\|per-slot\|DIR` | where slots keep compiled GPU kernels: shared (default: the persistent CuPy and CUDA caches an ordinary woof run uses, so only the first job on the machine compiles), per-slot (each slot's own empty cache under --workdir, the old isolation) or a shared directory DIR |
| `--max-idle-s` | exit after this long with nothing to claim |
| `--mem-margin-gib GIB` | card memory kept free beside the reservations (default 1, an assumption) |
| `--mps` | start (or reuse) the CUDA MPS control daemon so packed slots' kernels run concurrently instead of time-slicing; refused when nvidia-cuda-mps-control is missing |
| `--mps-active-thread-percentage PCT` | CUDA_MPS_ACTIVE_THREAD_PERCENTAGE for every slot (1-100; default unset: MPS shares SMs dynamically) |
| `--mps-dir DIR` | MPS pipe/ and log/ directories (default: a short directory under the system temp; the entrypoint uses $WOOF_SCRATCH/mps) |
| `--no-gpu` | CPU slots only (no GPU lock, CUDA_VISIBLE_DEVICES=-1) |
| `--poll-s` | idle poll interval, jittered (default 30) |
| `--queue QUEUE_URL` | the queue, as a flag (what the deploy renderers and the container entrypoint write) |
| `--runner-cmd TEMPLATE` | command run per job; placeholders {python}, {job}, {job_id}, {attempt}, {workdir}, {result}, {gpu_uuid}, {queue} (default: {python} -m woof energy hindcast run-local {job}) |
| `--slots` | with --no-gpu: CPU slots to run (default 1) |
| `--slots-per-gpu N\|auto` | concurrent jobs per GPU (default 1: one job per card, as before); auto = min(8, card memory / 3.4 GiB, CPUs per GPU). Above 1 a slot claims only a job whose declared memory fits the card |
| `--term-grace-s` | SIGTERM to SIGKILL grace for the runner (default 20) |
| `--timeout-s` | runner wall-clock limit (default 86400) |
| `--workdir DIR` | local scratch for job files and logs (default: a fresh directory under the system temp) |

## `woof enprod`

| argument | what it does |
|---|---|
| `[ENS_ROOT]` | ensemble root holding member_NNN/ run directories and ensemble-manifest.json (schema gpuwm-ensemble-manifest.v1), or the run folder of woof go --members --keep-member-files (schema gpuwm-ensemble-output.v2, one manifest per domain) |

| option | what it does |
|---|---|
| `--accept-status LIST` | comma-separated manifest member statuses to accept (default DONE,complete); a member with any other status, such as FAILED, is left out with a warning that names it, and the maps say how many members they are made of |
| `--domain dNN` | which domain to plot when members hold more than one (default: the single domain present, else a refusal) |
| `--dpi N` | PNG resolution (default 150) |
| `--engine {auto,rust,matplotlib}` | which renderer draws the panels (default auto). The render law puts weather fields on the Rust renderer: 'auto' and 'rust' use rw_ensbatch and refuse, with the way to build or fetch it, where it is missing; 'matplotlib' is the old route, used only when it is named |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--field LIST` | comma-separated product fields: visibility, fog_prob, refl, uh, uh01, uh02, uh03, precip, t2, wspd10, or 'all' (default refl; 'refl,uh' is the severe-convective pair) |
| `--make-fixture DIR` | write a synthetic ensemble (members + manifest) to DIR and exit, for exercising the suite without a real ensemble |
| `--members N` | --make-fixture member count (default 5) |
| `--nan-policy {mask,refuse}` | what to do with a non-finite member value -- NaN or +/-Inf (default mask): 'mask' leaves the cell empty and the map says how many cells are empty because some members have no value there; 'refuse' fails the whole product naming the members |
| `--neighborhood-km LIST` | comma-separated neighborhood radii in km for the probability product (default 0 = point probability). Each member uses its maximum (minimum for visibility) within the radius before the ensemble fraction is taken. Refused on a grid whose cells are not square, such as a global latitude-longitude one |
| `--out DIR` | output directory for the PNGs (default out/enprod) |
| `--pmm-tie-rule {average,flat-index}` | how the probability-matched mean resolves equal means (default average): 'average' gives every point in a tie the group's mean intensity and stays between the weakest and the strongest member there, as the maps of the ensemble run itself do; 'flat-index' is Ebert's algorithm exactly and paints a deterministic but meaningless row-major gradient across a plateau |
| `--products LIST` | comma-separated products: mean, spread, prob, paintball, pmm, max, or 'all' (default). 'all' draws pmm, the probability-matched mean, of echo and precipitation only; of another field it is drawn when pmm is named |
| `--source-label TEXT` | model/provenance label stamped on every plot (default WOOF-ArWen) |
| `--threshold LIST` | comma-separated thresholds in the field's own units; default is the field's own (refl 40 dBZ, uh 75 m2 s-2; a member on the threshold counts; visibility strictly below 1000 and 400 m). Every threshold gets its own probability and paintball plot |
| `--timeidx N\|all` | index into the valid times every member shares, or 'all' (default) |

## `woof ensemble`

| argument | what it does |
|---|---|
| `[CONFIG]` | an experiment TOML or stock WRF directory; the source and domain tree choose the preparation route |

| option | what it does |
|---|---|
| `--accept-licence LICENCE` | explicitly accept a model row's exact restricted/unresolved weight licence; repeat for multiple licences |
| `--allow-shared-gpu` | admit shared-card WRF-input execution through the existing memory gate |
| `--arwen-plus` | EXPERIMENTAL: WOOF-ArWen+, the fused fast paths, on every domain whose configuration they hold; a run they hold no part of is refused by name before anything is fetched (docs/arwen-plus.md). The same as ARWEN_PLUS=1 |
| `--benchmark` | with --wrfinput: record forecast timing without products or postforecast verification |
| `--bound-config CONFIG` | _(accepted, but not listed by --help)_ |
| `--branch-from PARENTS` | branch members from saved checkpoints in a parent-list JSON |
| `--branch-hours` | with --branch-from: forecast hours after each parent checkpoint (default 1) |
| `--branch-surface` | with --branch-from: also apply the WoFS seeded soil-moisture and SST draws after restore |
| `--card` | target card for domain sizing and tiled execution, e.g. 16gb |
| `--cards all\|0,1` | cards the ensemble's members run on: all visible cards or visible ordinals |
| `--center LAT,LON` | regional domain center; with no CONFIG, makes a 3 km domain there and runs one forecast on it, or an ensemble when --members or woof ensemble asks for one |
| `--checkpoint-at WRF_TIME[,WRF_TIME...]` | keep selected scheduled WRF-input checkpoints (WRF valid times or end) |
| `--child-strip I,J,NX,NY,RATIO[,WIDTH]` | save a perimeter strip for an offline child. --met-em writes for active direct nests by default. Use off to disable. Use one-based parent starts and child mass-cell counts, 'namelist' for direct children of d01, or a separate namelist.input path. Repeat for siblings. |
| `--cycle YYYY-MM-DDTHH\|latest` | download routes only: run the config at this cycle; wins over the config's [fetch] cycle the way --transport does. The config is re-timed (start time, delayed nests, namelists) into <outdir>/cycles/<cycle>/; latest is resolved once, under the run's posting rule (as posted: the newest cycle whose start needs are posted) |
| `--cyclone-products JSON` | JSON common_grid and optional grid_id/products; ordinary go accumulates max-wind, gust, min-pressure and track at every committed step |
| `--data-dir DIR` | download routes only: use the files in DIR that match this run and download the rest, instead of the automatically managed request cache. A file there is never moved: one that does not match is named, and this run's files go in a request-* folder in DIR |
| `--devices N` | resident slab count; replaces [devices] count |
| `--dry-run` | validate the route and show how to launch it; fetch and run nothing |
| `--edge-advect-minutes MIN` | Experimental for WRF inputs, off by default. Advect vapor, potential temperature and winds along edges. MIN must divide each interval. In a 3 km test, 15 min shortened a 209 km rain band to 166 km. |
| `--edge-hold KM` | Hydrometeor envelope in km (0 keeps the linear table). With WRF inputs, opt into linear GPUWM wrfbdy hydrometeor tables. Prepare them with lbc_hydrometeor_envelope_km = 0. Experimental Morrison handover derives missing number tables in correct mode. Without the flag WRF inputs retain flow-dependent condensate. |
| `--ensemble-seed` | the member seed root; the same root and start time draw the same members |
| `--era5-provider {arco,cds}` | ERA5 provider for an ERA5 start: arco reads Google's public hourly ERA5 archive without a key, cds uses Copernicus credentials (default: arco; cds when a Copernicus key is present and the public archive does not hold the window yet) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--extent-km` | domain width when creating a domain (default 900 km) |
| `--family-weights ai=0.5,physics=0.5` | family probability masses, must sum to 1; defaults to member shares |
| `--geog-root DIR` | override the geography tree (default: the config's [case_data].geog_root or [static].geog_root, otherwise the staged WPS_GEOG tree) |
| `--gpu-uuid` | WRF inputs: select the supervised worker GPU |
| `--grib2` | write native surface and pressure-level GRIB2 as each frame lands, then <run>/grib2-grib2.zip |
| `--health-debug` | WRF inputs: write detailed health diagnostics |
| `--history-compression {deflate,none}` | history frame storage: deflate (default; lossless NetCDF-4, the same values in about a third of the disk) or none (classic CDF-2). Also GPUWM_HISTORY_COMPRESSION |
| `--history-interval SECONDS` | history frame interval when creating a generated-source domain |
| `--hosts HOST:CARDS,...` | EXPERIMENTAL: run the [devices] split's ranks on several machines, e.g. hostA:0-7,hostB:0-7: one rank per card listed, the first host is this one, the others are started over ssh with the same command and need the same installation and inputs at the same paths and NCCL (nvidia-nccl-cu13); replaces [devices] count and ids |
| `--hours` | forecast duration when creating a domain (default 3 h) |
| `--hydro on\|off\|SETTINGS.toml` | hydro is opt-in: --hydro on couples NextGen hydro wherever a hydrofabric covers the domain; a TOML file selects settings; without it the forecast has no hydro |
| `--icechunk-delete-after-commit` | delete each history frame once the store has committed it, so the disk holds only the export's backlog; the model waits for space when the disk runs low (same as [output] icechunk_delete_after_commit) |
| `--icechunk-store URL` | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |
| `--init` | initial UTC analysis/cycle, YYYY-MM-DDTHH or latest (default with --center: --cycle, else latest) |
| `--initial-inputs JSON` | a separate packaged analysis for the initial state (woof prep --initial-inputs); the fetched source still supplies every lateral boundary, and the forecast starts at the preparation head while the later boundary times are built |
| `--keep-checkpoints N` | how many complete checkpoint sets the run keeps in its folder (default 1, enough to resume); 0 keeps every hourly set, which a later branch or downscale from an earlier checkpoint needs |
| `--keep-member-files` | also keep every member's full history files; without it an ensemble keeps each member's surface fields and any-point column store |
| `--lake-ice {observed,wps}` | lake ice of the start: observed freezes lakes the IMS daily analysis sees frozen, fetched only when a domain has lakes (default; HRRR and RRFS keep their own ice and ask it only for lakes they hold below freezing without ice); wps keeps the source's ice and fetches nothing. Written as [ingest] lake_ice |
| `--lake-state {auto,forcing,glsea,era5-land,era5,acspo-l3s,acspo-l3s-na,observed,stated}` | WRF and met_em inputs: where the lakes start from at a cold start: auto (default) requests the analysis of an automatic source that covers the domain's lakes (the NOAA GLERL Great Lakes analysis), forcing keeps the input files' own lake surface and requests nothing, or a source-table row by id |
| `--lake-state-path FILE` | WRF and met_em inputs: the acquired CF NetCDF file a --lake-state row reads, for a row with no download address |
| `--lakes {clm,ic,off}` | opt-in lakes (clm is recommended where lakes matter, but not for Great Lakes lake-effect snow; see docs/lakes.md): clm = WRF's CLM lake model with WPS bathymetry, lakes started from GLSEA where it covers and ERA5's FLake state elsewhere; ic = that initial state only; off = the defaults |
| `--late-after-minutes MIN` | download routes only: how far past its scheduled time a lead may be before the run stops with exit 75; wins over the config's [fetch] late_after_minutes and the source row's budget |
| `--levels` | model levels when creating a domain (default 49) |
| `--live-products-width` | Accepted for compatibility. This option has no effect on this command. |
| `--max-lag-hours` | oldest lagged cycle (0 disables lags) |
| `--mcica-seed-mode {pressure,cell}` | RRTMG McICA seeding: pressure (default, upstream) or cell, a fixed hash of column id and radiation call time for `woof grad` finite-difference and ensemble legs (docs/grad.md); not upstream physics |
| `--member ID` | select one generated source trajectory; fetch accepts member lists |
| `--member-sharing {auto,mps,contexts}` | with --branch-from: how co-resident checkpoint branches share a card: a private MPS controller for this launch, or one CUDA context per member (default auto: MPS where the controller exists) |
| `--members N` | make an N-member ensemble with aggregate products |
| `--members-per-card auto\|N` | most members at once on each card (default auto: as many priced members as the card's free memory holds; two for a roster, up to 4 for checkpoint branches) |
| `--native-shared-gpu` | with --wrfinput: proceed on a shared GPU |
| `--nest-at LAT,LON[@TIME]` | spawn a storm-following nest at this point (at TIME, an ISO time or seconds into the run; default the first step); repeatable |
| `--nn NN.toml` | opt-in neural-network column physics from the [nn] table of this TOML file (docs/nn-physics.md); mode = "tap" records a scheme's inputs and tendencies as training data and leaves the forecast unchanged; "residual" and "replace" apply a column model, which makes the run not WRF-identical |
| `--no-memory-gate` | skip the before-launch memory check that refuses a configuration whose binding phase cannot fit this card's free VRAM, and the forecast runner's own check of the same envelope; a model state too big to build at all is still refused |
| `--no-probe` | with --readiness: compute the schedule from the source table only and ask no host |
| `--no-skeb, --skeb` | stochastic kinetic-energy backscatter in every member (WRF's SKEBS; overrides [ensemble.stochastic] skebs; default: the config's, else on when members repeat a run with small changes) |
| `--no-soundings` | write no sounding store (<run>/columns) while the forecast runs, which otherwise takes a quarter of the CPU cores each hour; `woof soundings RUN` still draws from the histories afterwards. Also WOOF_COLUMNS=off and, in a run plan, run_options.columns = false |
| `--no-sppt, --sppt` | stochastically perturbed parameterization tendencies in every member (WRF's SPPT; overrides [ensemble.stochastic] sppt; default: the config's, else on when members repeat a run with small changes) |
| `--no-supervise` | WRF input directories only: integrate in this process under an existing device reservation |
| `--no-surface-fill` | disable fill soil/SST perturbations |
| `--no-verify-visuals` | skip postforecast observation verification; the physical run is unchanged (also WOOF_VERIFY_VISUALS=0) |
| `--no-wrf-hydro-gpu-exchange, --wrf-hydro-gpu-exchange` | on hex, run --wrf-hydro's conservative cell <-> LSM grid exchange on the GPU (the default on a GPU backend; the host route's words); --no-wrf-hydro-gpu-exchange keeps it on the host |
| `--nudging {off,spectral,grid}` | relax toward prepared source analyses; spectral keeps only the configured large-scale modes |
| `--outdir DIR` | output root for one timestamped run folder per launch, with forecast files, pictures and diagnostics (default <config-stem>-go beside the config); an existing run-... folder is used directly |
| `--output-config TOML` | Read [output] formats and icechunk_store from TOML; CLI values override it |
| `--output-format FORMATS` | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |
| `--physics-arms {fill,all,off}` | physics diversity in a created ensemble: fill (default) gives the members added beyond the real source trajectories the documented physics arms in turn; all gives every member an arm in turn; off keeps the config's own physics on every member |
| `--prepare-only` | fetch and stream prepared inputs without starting a forecast; its disk check admits the download and the preparation, and says beside them what the forecast from them will write |
| `--prepared-root DIR` | run this existing prepared bundle without fetch or preparation; add --restart to continue its checkpoint |
| `--prepared-store DIR` | EXPERIMENTAL (recipe and roster ensembles): with --prepare-only, publish each prepared member into DIR once per preparation binding; without it, restore every member DIR holds and prepare only the rest |
| `--prepared-store-restore {copy,move}` | how a restored member leaves the store: copy (default; the store is unchanged) or move (the entry is renamed into this run; for a store staged for one order) |
| `--products LIST` | which products the render stage draws: a comma-separated list of names, 'standard' (the default: about thirty maps a forecaster opens first), 'all' (every map the files can draw), or 'none' to stop after the forecast. The same spelling `woof render --products` takes |
| `--publish-cmd COMMAND` | optional delivery command; manifest JSON on stdin, no shell (default: off) |
| `--publish-root DIR` | local static web root (default: run output/www) |
| `--readiness` | print gpuwm.readiness.v1 for the config's fetch window on stdout and run nothing: exit 0 ready, 75 not yet, 2 refused |
| `--readiness-fold` | Accepted for compatibility. This option has no effect on this command. |
| `--recipe {wofs,time-lagged,multi-model,surface-state,member-roster}` | take each ensemble member from a real source trajectory: time-lagged runs earlier cycles of the config's own source over the same window, multi-model runs the trajectories --trajectories lists, surface-state runs seeded soil moisture scales and SST offsets from [ensemble.perturbation], member-roster runs named land and fixed surface arms from [ensemble.member_variants] |
| `--restart CHECKPOINT` | continue an existing checkpoint into fresh output; a checkpoint woof go wrote resumes, under the config the run was launched with, from the prepared bundle and WPS namelist its run folder records; other prepared-cache checkpoints also need --prepared-root. go keeps only the newest checkpoint set unless launched with --keep-checkpoints N (0 keeps every set) |
| `--restart-from WRFRST` | WRF inputs: start from native WRF restart state |
| `--restart-roster JSON` | continue the exact original members from a durable ensemble restart roster |
| `--resume-ensemble RUN` | retry unfinished checkpoint branches in RUN; preserve completed members and failed attempts |
| `--roster ROSTER.json` | EXPERIMENTAL: run the regional rows of a gpuwm.roster.v1 member roster as this ensemble's members (implies --recipe member-roster): a roster file, or a shipped table's name (storm-scale-N, N up to 64) stamped with this config's start, area and length |
| `--roster-donor donor.json` | a prepared gpuwm.donor-fields.v1 store for the roster's anomaly rows (default: fetched beside the expanded config) |
| `--roster-rows ID,ID` | only these regional rows of --roster (default: every regional row) |
| `--rrtmg-variant {rte-rrtmgp,rrtmg_legacy}` | WRF inputs: which scheme runs where the namelist asks for radiation 4 (RRTMG): rrtmg_legacy, the default, is WRF's own RRTMG; rte-rrtmgp is the newer RTE+RRTMGP, whose fluxes differ from WRF's. RTE+RRTMGP's radiation call costs about a third of RRTMG's (0.05 s against 0.16 s on a 251 x 201 x 50 grid) |
| `--run-seconds` | shorten a --wrfinput forecast inside its boundary coverage |
| `--run-stamp {on,off}` | put this run's forecast files, pictures and diagnostics in its own timestamped folder under --outdir (default on): --outdir/run-<YYYYMMDD>-<HHMMSS>Z_i<YYYYMMDD><HHMM>Z/ (launch instant UTC, then the model initialisation time; the _i part is omitted when the run's init time cannot be read). Successive runs of one configuration then never overwrite or interleave each other. 'off' writes straight into --outdir, which is what releases up to 2.4.1 did; it is kept only for a consumer still written against that and is a workaround, not a supported alternative |
| `--scale PRODUCT=MIN:MAX[:STEP]\|PRODUCT=standard` | draw PRODUCT on a fixed colour scale, in the units its colour bar shows: PRODUCT=MIN:MAX (about 20 bands), PRODUCT=MIN:MAX:STEP, or PRODUCT=standard for its standard scale with nothing fitted (all=standard: every product). Repeat for more products, e.g. --scale 2m_temperature=25:55:1. Without it a map whose scale follows its field is held, for the whole run, on the scale its first frame set (<run folder>/colour-scales) |
| `--section lat,lon,lat,lon\|FILE.json` | the line the vertical-section products (xsec:<fill>[/<overlay>...] in --products) are cut along, the same value `woof render --section` takes; a JSON file gives {start, end} or a {points, extend_km} polyline. Spell a line that starts with a minus sign as --section=-33.9,151.2,-34.1,151.3. An xsec: product with no line is refused before anything is fetched |
| `--smoke` | turn on HRRR-Smoke (transported smoke, its radiative feedback, RAVE fires); with 2.9.4 a full-CONUS step on 8 RTX 5090 cards took 3.50 s with it against 0.295 s without (not timed since) |
| `--smoke-radiation {on,off}` | explicit transported aerosol radiation feedback: on selects live SW/LW optics instead of aerosol climatology and shortwave-only smoke; off disables live feedback. Requires active optical mass rows; omitted preserves the recipe. See docs/solar-products.md |
| `--soil-source` | WRF inputs: original met_em and Vtable directory for soil recovery |
| `--source SOURCE[:N],...` | with a CONFIG that names no source, as woof import-namelist writes it: take the weather from this one, at the configuration's own start, length and area. With --center and no CONFIG: run one 3 km forecast from this source (left out, the newest HRRR cycle inside HRRR's area and GFS elsewhere). With --members N, a SOURCE:N count or mixture, or woof ensemble: a 3 km WoFS-shape ensemble, mixed family counts summing to --members; eligible registry ids: hrrr, hrrr-prs, gem-gdps, gem-hrdps, gem-rdps, icon-global, icon-global-ml, icon-eu, icon-d2, hrrr-ak, gfs, gfs-pressure, hafs-a, hafs-b, gdas, gefs-v11-flat, gefs-reforecast, gefs-reforecast-weekly, gefs-v11, gefs, aigfs, aigefs, ecmwf-open-data, ecmwf-open-data-0p1, ecmwf-ens, aifs, met-office-global, ukv, earth2, earth2-fcn3, earth2-sfno, earth2-pangu, earth2-aurora, earth2-fengwu, earth2-aifs, earth2-fuxi, earth2-stormcast, earth2-atlas, earth2-atlas-si, earth2-aifs2, earth2-aifs-ens, earth2-aifs2-ens, earth2-aurora15, earth2-aurora15-6h, earth2-aurora15-ensemble, earth2-aurora15-ensemble-6h, earth2-gencast-mini, earth2-weathernext2, earth2-weathernext2-model2, earth2-weathernext2-model3, earth2-weathernext2-model4, earth2-weathernext2-mini, earth2-weathernext-cyclones, earth2-weathernext-cyclones-mini, earth2-ucast, earth2-graphcast-operational, earth2-graphcast-small, earth2-stormcast-conus, earth2-atlas-crps, earth2-healda-v2, earth2-aida, rap-native, hrrr-native, nam218, rap, rap13, rap-native-na, nam, rrfs, rrfs-ens, rrfs-ens-ak, rrfs-ens-hi, rrfs-ens-pr, rrfs-public, era5, era5-l137, 20crv3, 20crv3-cf |
| `--spacing-km` | grid spacing when creating a domain (default 3 km) |
| `--stage-only STAGE` | Accepted for compatibility. This option has no effect on this command. |
| `--stages` | with --dry-run: also print the plan's notes and each stage's command line |
| `--start-over` | start at hour 0 even when the last run of this configuration stopped on a late source and left a checkpoint; without it, that run is continued from its checkpoint |
| `--static-cache-key` | Accepted for compatibility. This option has no effect on this command. |
| `--static-cache-root` | Accepted for compatibility. This option has no effect on this command. |
| `--storm-center LAT,LON` | vitals/tracker storm center in degrees |
| `--storm-merge SOURCE` | inner-core donor source; opt-in balanced initialization |
| `--storm-merge-grid SOUTH,WEST,DEGREES,NX,NY` | initialization lattice; background is resampled before insertion |
| `--storm-merge-input FILE` | a donor source file (repeatable; required with --storm-merge): the files the donor source's ordinary fetch writes |
| `--storm-merge-into-member` | the background is one ensemble member and the donor a deterministic core: each member takes the same inner core and keeps its own environment |
| `--storm-merge-perturb-member K/N` | TC-VP1: member K of an N-member ensemble takes its own balanced perturbation of the merged core (intensity, RMW, position) drawn from the packaged table |
| `--storm-merge-perturb-row ROW` | row of woof/data/tc/vortex_perturbation.json (default: default) |
| `--storm-merge-perturb-table TABLE.json` | a vortex perturbation table other than the packaged one |
| `--storm-merge-perturb-vitals VITALS.json` | tc-vitals/1 document (rw_tc_vitals) whose record at the initial time centres the draws |
| `--storm-merge-radius-km` | radius around --storm-center inside which the donor core replaces the background whole (default 150 km) |
| `--storm-merge-supplement ROLE=FILE` | a supplementary donor file under the role its packaged composition names (repeatable) |
| `--storm-merge-width-km` | width of the ring outside that radius over which the donor blends smoothly into the background (default 150 km) |
| `--storm-nests N\|auto\|off` | storm-following fine nests that spawn on their own: N dormant slots (or 'auto', priced from the card's free memory) watch the parent's 2-5 km updraft helicity, each nest follows its storm and stops when it decays, merges or leaves the domain. Overrides the config's [storm_nests] slots; 'off' removes the automatic slots (docs/storm-nests.md) |
| `--strip-child-dt SECONDS` | align the strip to an independent child step (decimal or fraction, e.g. 4/3) |
| `--strip-point LAT,LON,NX,NY,RATIO` | save a strip centred like downscale --point with a fixed --child-size |
| `--strip-start-seconds` | start strip output this many seconds after the parent starts |
| `--strip-steps` | write every N parent steps (default fits the remaining forecast in intervals up to 60 s, minimum one step; on a variable clock N counts the configured step) |
| `--supplement ROLE=PATH` | explicit preparation donor; repeat for multiple files. HRRR accepts PMSL=GRIB inside --data-dir and binds its bytes in the preparation source manifest |
| `--thompson-version {wrf_461,wrf_44}` | WRF inputs: classic Thompson generation; default: the one the files' producer TITLE names |
| `--tiles {off,auto,on}` | [tiles] mode for this launch's forecast: 'auto' streams a domain the card cannot hold through host memory, 'on' always streams, 'off' runs resident. A prepared bundle (--prepared-root, --restart) takes it as an execution control, never into its hash-bound config; a fetching launch runs a copy of the config with the mode re-stated, as --cycle does |
| `--trajectories FILE` | the multi-model member list: a JSON or TOML file of {source, cycle[, member]} entries, one per member (selects --recipe multi-model) |
| `--transport {auto,aws,dwd,ecmwf,gdex,google,msc,ncei,ncei-0p5,ncei-1p0,ncei-2020,nomads,s3,source-coop,spring-2024,summer-2023,winter-2024}` | download routes only: pin the fetch stage to one host of the source's endpoint ladder, the value `woof fetch --transport` takes; wins over the config's [fetch] transport, and the plan says which it used |
| `--units {auto,us,metric}` | the units of every map: us (F, inches), metric (C, mm, cm of snow), or auto (default): US units for a run in the United States and metric units everywhere else. Wind stays in knots |
| `--verify-inputs {stamp,full}` | how inputs already on disk are verified: 'stamp' (the default, except on Windows) reuses a file's sha256 without reading it while its device, inode, size, mtime and ctime are identical to the full read that last proved it, and reads it again on any difference; 'full' reads every byte at every check (an audit; slow on a large cycle). Sets WOOF_VERIFY for every stage this command starts; receipts record which ran |
| `--vortex-init {off,relocate}` | TC initial vortex: relocate = relocation and intensity correction toward TC vitals |
| `--vortex-size-change-limit FRACTION` | largest RMW change of one relocation (default 0.15, the published per-cycle bound) |
| `--vortex-vitals VITALS.json` | tc-vitals/1 document (rw_tc_vitals) holding the record at the initial time |
| `--vram-gib` | card memory in GiB for domain sizing and tiled execution |
| `--wait-for-cycle` | download routes only: wait for a cycle whose first hours are due more than 24 h from now; without it (or the config's [fetch] wait_for_cycle = true) such a cycle is refused with its date and the wait, since it is most often a typo |
| `--warm-kernels` | Accepted for compatibility. This option has no effect on this command. Automatic warm-up is controlled separately by `WOOF_KERNEL_PLAN`. |
| `--waves {on,off}` | couple spectral ocean waves on the parent grid (default off) |
| `--waves-options JSON` | wave source_pack, nf, nd, coarsening, interval_seconds, render_interval_seconds, roughness_feedback and stations |
| `--when-late {stop,previous-cycle}` | download routes only: what a lead later than that does. 'stop' (the default) stops the run with exit 75, and the same command goes on from there once the lead posts. 'previous-cycle' finishes: the hour's edges come from the newest earlier cycle that holds it; also on the command that goes on with a stopped run. Wins over the config's [fetch] when_late |
| `--whole-cycle` | download routes only: the fetch stage waits for the whole cycle (the old rule) instead of taking each lead as it posts; wins over the config's [fetch] as_posted |
| `--wind-amplitude` | fill uniform U/V amplitude in m/s; 0 disables it |
| `--wind-farms uswtdb\|TABLE\|off` | opt-in Fitch turbine drag and TKE from USWTDB or a WRF/JSON turbine table |
| `--wps-namelist PATH` | with --prepared-root: the exact WPS authority required by a single-domain portable bundle |
| `--wrf-hydro HYDRO.NAMELIST` | couple WRF-Hydro's routing (the opt-in under optional/wrf_hydro, WOOF_ENABLE_WRF_HYDRO=1) to the LSM as WRF built with WRF_HYDRO does, from this hydro.namelist; distinct from --hydro (NextGen) |
| `--wrf-hydro-output DIR` | where --wrf-hydro writes frxst_pts_out.txt and its CHRTOUT/RTOUT files (default: wrf_hydro_output in the working directory) |
| `--wrf-hydro-version {wrf_481,wrf_471}` | the WRF-Hydro tree --wrf-hydro follows: wrf_481 (WRF 4.8.1's hydro/, the default: a reservoir reach on Route_Link reaches passes its outflow downstream) or wrf_471 (WRF 4.7.1's, which overwrites that outflow with zero) |
| `--wrfinput DIR` | run a stock real.exe directory containing namelist.input, wrfinput_d0N and wrfbdy_d01 through the shared WRF forecast route |

## `woof ensemble-products`

| argument | what it does |
|---|---|
| `run` | the finished ensemble: its ensemble-set.json, ensemble-manifest.json or their folder |

| option | what it does |
|---|---|
| `--all-frames` | process every retained exact-clock frame, including sub-hourly times |
| `--dx-m` | grid spacing in metres for the box widths of the radar score, and for the neighbourhood products when the manifest gives none (default: measured from each grid's own points) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--member-map` | JSON naming each member's family and weight, for a run whose receipts predate them: {"0": {"family": "ai", "family_weight": 0.5}, ...} |
| `--members LIST.json` | EXPERIMENTAL: pool the members a LIST.json names (woof.ensemble.pool) into --out |
| `--mrms-cache` | folder of MRMS composite frames to read and fill (default OUT/mrms-cache) |
| `--neighbourhood` | also reduce and draw the NMEP/LPMM products the manifest declares (off by default) |
| `--offline` | read MRMS frames only from the cache; a valid time not in it stops the run instead of being fetched |
| `--out` | folder for the product frames, pictures and family-products.json |
| `--render-fields` | comma-separated headline fields to render in addition to refl (e.g. refl,uh) |
| `--renderer` | the Rust ensemble renderer to use (default: the installed one, or WOOF_ENSEMBLE_RENDERER) |
| `--valid-time` | a valid time to process, YYYY-MM-DDTHH:MM:SS; repeatable (default: every whole hour the members hold) |

## `woof ensemble-products --members`

| option | what it does |
|---|---|
| `--heavy-rain` | accepted and changes nothing: the heavy-rain amounts (2 in within an hour, 2 to 12 in since the start, 1 to 8 in over 24 h, 1 to 12 in over 48 h) are in every set |
| `--hour VALID` | draw only this valid time (repeatable; 2026-11-18T09:00:00) into --out, beside the hours from earlier calls. Totals still count from the product's start |
| `--lattice ROSTER.json` | the roster: its cycle and hours bound the product window |
| `--members LIST.json` | member pool folders: a JSON list of folders or {pool, id, label, engine, lagHours}; stamps and the paintball key name each member by its id and label |
| `--neighbourhood KM[,KM]` | the distances of the chance maps of each reflectivity, rain and updraft-helicity event anywhere within KM of a point (ens_nmep_<field>; default 40, which is 25 miles; none leaves them out) |
| `--out DIR` | folder for pooled output |
| `--percentile` | EXPERIMENTAL: also draw the 10th, 25th, 50th, 75th and 90th percentiles across members of the rain windows, the rain total, 10 m wind and gust (ens_pct<NN>_<field>) |
| `--remove-engine-bias BIAS.json` | subtract {engine: {field: offset}} from each engine's members (off by default) |
| `--renderer` | renderer executable for the pooled maps |
| `--source-label WORDS` | the words in the maps' source slot, for example the members' starts and edges |

## `woof estimate`

| argument | what it does |
|---|---|
| `[CONFIG]` | experiment TOML (WRF grid, or [model] engine = "hex") |

| option | what it does |
|---|---|
| `--calibrate N` | run N model steps of CONFIG on this box (after --warmup steps) and extrapolate; reports measured against predicted and records a local calibration |
| `--calibrate-timeout S` | give up calibrating after S seconds |
| `--card, --gpu NAME` | price on this card from the built-in table instead of detecting this box's (see --list-cards) |
| `--copies N` | price N identical runs sharing the card (at most what admission allows) |
| `--da {3dvar,letkf}` | add a data-assimilation phase |
| `--da-cycles N` | analyses in the run (default 1) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--first-run` | first woof run on this box (adds the measured 31 s) |
| `--json` | print the woof.runtime-estimate.v1 document |
| `--list-cards` | print the built-in card table and exit |
| `--members N` | LETKF ensemble size |
| `--mps` | the shared card runs CUDA MPS |
| `--no-calibration` | ignore any stored local calibration |
| `--no-record` | with --calibrate: do not store the calibration |
| `--prepared` | the inputs are already prepared: no prepare phase |
| `--prepared-root DIR` | with --calibrate: run this prepared bundle instead of fetching and preparing |
| `--runner TOML` | a [runner] table: card, backend, vram_gib, bandwidth_gbs, sm_count, fp32_tflops, pinned_gbps, host_ram_gib, cpu_cores, gpus, slots_per_gpu, mps; its keys override the card row and detection |
| `--slots N\|auto` | runs sharing one card (the multi-run runs_per_gpu / energy worker --slots-per-gpu grammar); admission by priced peak memory |
| `--warmup N` | steps discarded before --calibrate measures (default 5: compile, first touch) |

## `woof estimate-tracks`

| option | what it does |
|---|---|
| `--cards LIST` | comma-separated cards to price (default: every card in DEFAULT_CARDS, A6000 first) |
| `--compression LOW,HIGH` | stored/raw compression band (default: 0.26,0.40) |
| `--d01-margin-km KM` | d01 margin on every side of the track envelope (default: 60) |
| `--d03-n N` | d03 columns per side (default: 325) |
| `--drop-when COL=VALUE` | drop rows whose COL equals VALUE (e.g. a receiver's no-fix flag); repeatable |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--height-col COL` | height column, metres (default: height) |
| `--height-datum {msl,agl}` | heights above mean sea level or above ground (default: msl) |
| `--height-fallback-col COL` | column used where the height is blank; repeatable, tried in order |
| `--lat-col COL` | latitude column, degrees (default: lat) |
| `--lon-col COL` | longitude column, degrees (default: lon) |
| `--mapping FILE` | JSON or TOML column mapping with keys time, lat, lon, height, height_fallback, time_format, height_datum, drop_when |
| `--min-climb M` | climb above the starting ground, metres, that makes a launch (default: 300) |
| `--nz N` | mass levels on every domain (default: 256) |
| `--output, -o PATH` | write the JSON here instead of stdout |
| `--output-interval-s S` | d03 history interval in seconds (default: 120) |
| `--output-preset PRESET` | [output] history preset the d03 frames are priced with, by the disk planner (default: balloon) |
| `--paths FILE\|DIR` | 3-D path files (.csv, .tsv, .json, .parquet), one track each, read by woof.track (a directory contributes the files directly inside it) |
| `--per-track` | keep every track's rows in the JSON |
| `--prices JSON` | price table with the shape of woof.track_estimate.AWS_PRICES |
| `--select PATTERNS` | comma-separated shell patterns on track name |
| `--time-col COL` | time column (default: time) |
| `--time-format FMT` | a Python strptime format, or 'epoch' for Unix seconds (default: ISO 8601, date and time joined by a space or T); times without a zone are UTC |
| `--tracks JSON` | JSON list of {name, duration_h, envelope_km: [ew, ns]} rows or Track3D documents (or {"tracks": [...]}, or one Track3D document) |

## `woof export`

| argument | what it does |
|---|---|
| `[INPUT ...]` | history files, folders holding them, .gz history files, or ZIPs |

| option | what it does |
|---|---|
| `--append` | add these frames to the export in --out (one frame at a time) |
| `--channels` | additional lexicon channels, comma separated |
| `--chunk-yx SHAPE` | horizontal chunk shape: auto (default; 512x512 tiles for planes over 1024x1024 cells, one chunk otherwise), full, or NY,NX |
| `--config TOML` | the run's configuration; its SHA-256 is recorded |
| `--domains LIST` | e.g. d01,d02 |
| `--earth2 PROFILE` | the fixed Earth2 grid profile to export onto; --list shows them |
| `--end TIME` | last valid time kept |
| `--every HOURS` | keep frames on multiples of HOURS from the run's start |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--finalize` | close the export in --out after --append calls |
| `--for CONSUMER[,CONSUMER]` | comma-separated consumer models whose input channels the export must carry |
| `--icechunk-branch NAME` | Icechunk branch name (default: main) |
| `--icechunk-message TEXT` | Icechunk commit message |
| `--icechunk-repo DIR` | also mirror the exported dNN.zarr datasets into an Icechunk repository |
| `--json` | with --list: the options document; otherwise: progress as JSON lines |
| `--keep-zarr-staging` | with --icechunk-repo: keep the staged dNN.zarr output in --out |
| `--list` | print the level sets, variables and naming schemes |
| `--out DIR` | the export folder (one dNN.zarr per domain, README.txt, receipt) |
| `--overwrite` | replace an earlier export in --out |
| `--regrid {bilinear,area-mean}` | latlon method (default bilinear) |
| `--skip-unavailable` | write the variables the files can make and record the rest |
| `--start TIME` | first valid time kept |
| `--threads N` | worker threads (default: every core) |
| `--zip` | also write <out>-ml.zip (stored entries, opens in place) |

## `woof export-awips`

| argument | what it does |
|---|---|
| `[INPUT ...]` | history files, run folders, .gz histories or a history ZIP (a hex run: its converted Lambert or latitude-longitude files) |

| option | what it does |
|---|---|
| `--append` | write only the frames the folder does not hold yet; repeat it while a forecast runs |
| `--band {S,C,X}` | radar band, default S (WSR-88D) |
| `--domains` | comma-separated d01,d02,... (default: all) |
| `--end` | last UTC valid time to write |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--fields` | comma-separated fields (--list names them); a named field this forecast's microphysics cannot give refuses the export (default: every field it can) |
| `--formats` | grib2, netcdf or both (default) |
| `--heights-agl M,M,...\|none` | heights above ground in metres (default 1000,4000) |
| `--heights-msl M,M,...\|mrms\|none` | heights above sea level in metres (default mrms: the 33 heights of the MRMS volumes, 500 to 19000) |
| `--isotherms C,C,...\|none` | isotherms in degrees Celsius (default 0,-10,-20; write a leading minus as --isotherms=-10) |
| `--json` | machine-readable list or progress |
| `--list` | show every field with its GRIB2 code and AWIPS II name |
| `--microphysics SCHEME` | the scheme the forecast ran, for a history that does not say (a converted hex run other than P3): a WRF number or a hex name (mp_wsm6, mp_thompson, mp_thompson_aerosols, mp_nssl2m, mp_tempo) |
| `--min-dbz` | differential reflectivity, specific differential phase and correlation coefficient are missing below this reflectivity, default 0 dBZ |
| `--model-name` | the model's name in AWIPS II and in the file names |
| `--native-levels` | also write every model level, with its height in the NetCDF file |
| `--no-localization` | leave the AWIPS II localisation files out |
| `--operator {auto,finite-particle,bulk}` | scattering operator: auto (default) is finite-particle T-matrix where the microphysics has a size-distribution closure (Thompson 8 and 28, Milbrandt-Yau 9, NSSL 18, P3 50 to 53), else the S-band bulk operator |
| `--out` | export folder |
| `--reflectivity {model,operator}` | reflectivity values: model (default) is the history's REFL_10CM, as every map draws it; operator is the scattering operator's own (always, for C and X) |
| `--start` | first UTC valid time to write |
| `--threads` | Rust worker threads (default: every core) |
| `--times` | comma-separated UTC valid times, YYYY-MM-DDTHH:MM:SS (default: all) |

## `woof export-grib2`

| argument | what it does |
|---|---|
| `[INPUT ...]` | history files, a run folder, gzip files or a history ZIP to export |

| option | what it does |
|---|---|
| `--append` | append chronologically ordered frames |
| `--bits` | quantization bits, default 20 |
| `--definitions {woof,renderer,arwen,upp}` | who computes the fields: woof (default, the WOOF post-processor, catalog woof-post/v1); renderer takes the fields the product maps draw from the renderer's own diagnostics (arwen is the same); upp is a one-release alias of woof |
| `--domains` | comma-separated d01,d02,... |
| `--end` | last UTC valid time to write |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--extrema-interval-seconds SECONDS` | window ending at each frame for maximum and minimum updraft helicity (rotation tracks), maximum 10 m wind, rain, snow and snowfall (default 3600, hourly; 0 writes none); built from the frames inside the window, so pass the whole run folder |
| `--fields {standard,surface,pressure,all}` | standard (default) and all write the surface and pressure-level files; surface or pressure writes that one only |
| `--finalize` | close an incremental export |
| `--gust {auto,similarity,tke}` | surface gust method: auto (default) is the lower of the two others, scored against airport reports; tke is the strongest boundary-layer wind its turbulence can bring down, with the history's TKE (TKE_PBL or QKE) or else the surface layer's; similarity is the 10 m wind and 7.71 times the surface layer's turbulent wind |
| `--json` | machine-readable options or progress |
| `--levels` | comma-separated hPa levels, default 100 through 1000 by 25 |
| `--list` | show field and packing options |
| `--out` | export directory |
| `--packing {complex,simple}` | GRIB2 packing: complex (default, spatial differencing, smaller files) or simple |
| `--post-device {auto,gpu,cpu}` | where products are computed: auto (default) uses a GPU with room, else the CPU |
| `--start` | first UTC valid time to write |
| `--threads` | Rust worker threads |
| `--times` | comma-separated UTC valid times |
| `--upp-control {srw,rapr}` | composite reflectivity level label: srw (default) writes the entire-atmosphere layer 200, rapr writes 10 as RAP and HRRR files do |
| `--winds {grid,earth}` | wind component frame, default grid-relative; 100 m components are always earth-relative |
| `--zip` | write sibling <out>-grib2.zip |

## `woof fetch`

| option | what it does |
|---|---|
| `--accept-inventory-change` | the default since 3.0.11, kept for old command lines: when the live provider inventory yields a different record count than this WOOF-ArWen was certified against, one line names both counts, the live count becomes the bar and the fetch manifest records the change; the bridge downstream still selects every field by exact identity |
| `--accept-licence LICENCE` | explicitly accept a model row's exact restricted/unresolved weight licence; repeat for multiple licences |
| `--all-levels` | gfs/gdas only: take every isobaric level the product publishes instead of choosing a ladder. On the default NOMADS grib-filter transport this selects every level; with --mode full-file the whole object already carries every level and this declares them all for the decode. Either way level subsetting stays an opt-in bandwidth saver rather than a ceiling on the model top |
| `--analyzed-aerosol` | the preparation reads the source's analyzed aerosol numbers (QNWFA/QNIFA), so a subset fetch selects them too; implied by the native forecast chain when an mp=28 domain asks for the analyzed aerosol |
| `--area LAT0,LON0,LAT1,LON1` | bounding box corners in degrees (order free); allow several degrees of margin beyond the outer domain -- for gfs, 15 deg, so every model lake's nearest source-water donor lies inside the crop (a lake whose nearest donor may lie outside it is counted; `woof domain` suggests areas with this margin built in) |
| `--as-posted` | fetch each lead the moment one host holds all of it, in lead order, writing <out>/posting/ (schedule.json and one fNNN.json per verified lead) as the manifest grows; the default. --cycle latest is then the newest cycle whose first leads are posted. A lead later than its budget stops the fetch with exit 75 and posting/failed.json; a re-run resumes from the fetched prefix |
| `--author-front-door-manifest` | author the front-door input manifest for the fetched series; requires --wps-namelist and --experiment-config (--bridge defaults to the built decoder this install resolves) |
| `--bridge EXE` | built gfs_grib2_bridge executable; omit it and the same resolver `woof go` uses finds the one this install has (checkout build, recast-woof-rda, then ~/.woof/bridges -- see woof doctor) |
| `--cache-dir DIR` | --engine rust only (hrrr, gfs/gdas --mode full-file): wx-core disk cache root, keyed by URL and byte range, so a re-run or an overlapping window re-reads bytes instead of re-downloading them |
| `--cadence HOURS` | forecast-hour cadence: gfs any positive whole-hour spacing whose requested leads are published (default 1 to f120, 3 past it); gdas any whole number of hours that divides --hours, on its hourly f000..f009 ladder (default 1; --hours 0 is a single lead, which a cadence has nothing to space); era5 any positive whole number of hours that divides --hours (default 1; the EDA product publishes 3-hourly, so it takes multiples of 3, default 6); hrrr is hourly. On a table route any whole number of hours at which the cycle's ladder publishes every lead of the window and the preparation takes the series, default the row's own -- a cadence off the publisher's ladder refuses and names the ladder |
| `--companion-cache DIR` | for a route whose members share a companion (rrfs-ens): keep each companion object once under DIR/<cycle folder>/ and hard-link it into --out; the members of one cycle fetched with the same DIR move the companion once |
| `--cycle YYYY-MM-DDTHH\|latest` | model cycle (UTC); 'latest' resolves the newest cycle this source can serve, from the initialization grid and publication lag its registry row or route declares -- probed against the mirrors where the source publishes objects to probe, and taken from the declared lag where it does not (a reanalysis published on a delay has a latest, and it is that delay). A source that declares neither is refused by name |
| `--da-background NAME` | earth2-aida: the forecast its background comes from. ifs-ens (default, AIDA's training background): the IFS ENS perturbed member 1 from the latest 00/06/12/18 UTC init whose leads land on or bracket the background time, interpolated per variable between two leads when none lands on it; gfs: NOAA GFS under the same names; woof:<folder>: member 0 of a woof Earth-2 forecast on AIDA's 0.25 degree grid. gfs and woof: are OUT OF AIDA'S TRAINING DISTRIBUTION; a background missing a field is refused |
| `--da-background-init YYYY-MM-DDTHH` | earth2-aida: the background forecast's init (default: the latest at or before the background time) |
| `--da-background-leads LOW,HIGH` | earth2-aida: two published leads (hours) of the background forecast to interpolate between (default: one landing on the background time, else the two bracketing it); a diagnostic, e.g. 3,9 interpolates across the exact lead 6 |
| `--da-background-members` | earth2-aida ensembles: member k takes IFS ENS perturbed member k + 1 as its background (member 0 keeps AIDA's member 1); refused for HealDA v2, which has no background |
| `--da-inflate ALPHA` | Earth-2 analysis ensembles (opt-in): scale each member past 0 about the control, x0 + ALPHA (x - x0) (multiplicative inflation of the analysis spread; member 0 is unchanged and runs, unwritten, when not requested); off by default |
| `--da-obs-deny TYPES` | Earth-2 analysis rows (earth2-aida, earth2-healda-v2): leave these observation types out of every member, a comma list of streams or AIDA slots (adpsfc, satwnd, gpsro, 1bamua ...), PrepBUFR classes (ADPUPA, AIRCFT ...), report types (120) or satellites; also for one analysis |
| `--da-obs-half-width HOURS` | earth2-aida: narrow each update's observation window to +-HOURS around it (the model reads at most its training +-1.5 h); HealDA v2's frame windows are fixed at +-3 h |
| `--da-obs-perturb SCALE` | Earth-2 analysis ensembles: add Gaussian noise of SCALE x the observation error (WRFDA OBSPROC obserr.txt, by platform, variable and pressure) to each conventional temperature, dew point, wind and pressure report of every member past 0 |
| `--da-obs-thin FRACTION` | Earth-2 analysis ensembles (earth2-aida, earth2-healda-v2, with --member 0,1,...): each member past 0 keeps FRACTION of the reports of every stratum (observation type and platform, 10 degree box), a different random subset per member; member 0 is the unperturbed control |
| `--earth2-amv SOURCES` | Earth-2 analysis rows with a WIS2 --earth2-obs mode (opt-in): add the AMVs WIS2 lacks to satwnd from NOAA's open archives, a comma list of goes (GOES-R ABI derived motion winds, from bkr/geo's point stores; goes-nodd reads NOAA's files instead) and himawari (AHI NESDIS winds); WIS2 keeps a satellite's product-hour it already holds |
| `--earth2-batch-root` | shared generated-member batch folder |
| `--earth2-batch-size` | members per admitted GPU sub-batch |
| `--earth2-ic-analysis DIR` | Earth-2 forecast rows: start from a finished Earth-2 analysis folder (a fetch of earth2-healda-v2 or earth2-aida) instead of running it; its model and cycle are checked. Repeat for each input-history time (T-6 h ...); times without a folder are run |
| `--earth2-ic-source NAME` | Earth-2 sources: the analysis the model starts from (a runtime row of woof/authorities/earth2-models.v1.json: era5, gfs, hrrr, ifs, or an Earth-2 analysis earth2-healda-v2 / earth2-aida, which woof runs at --cycle, any minute, and at each input-history time the row reads); default the model row's own (IFS for the AIFS rows, else ERA5) |
| `--earth2-members` | complete comma-separated Earth-2 noise-id roster |
| `--earth2-obs {nnja,wis2,nnja+wis2,wis2-only}` | Earth-2 analysis rows (earth2-healda-v2, earth2-aida): the observations assimilated. nnja (default): the model's NNJA archive; wis2: the streams the WIS2 Global Cache archive covers (bkr/obs/wis2.icechunk, woof.obs.wis2's QC: conventional, GPS-RO, AMVs, AMSU-A, and for HealDA v2 IASI and CrIS) from WIS2, the rest from NNJA; nnja+wis2: NNJA plus each WIS2 report it lacks; wis2-only: WIS2 alone |
| `--earth2-weights-package` | local pinned Earth2Studio weight package |
| `--engine {auto,rust,python}` | hrrr, and gfs/gdas --mode full-file: which downloader moves the bytes. 'rust' is the vendored rw_fetch backbone (parallel range GETs, .idx coalescing, the cross-process NOMADS rate governor, a disk cache); 'python' is the stdlib transport and always works; 'auto' (default) uses the backbone when it is built |
| `--era5-product {reanalysis,ensemble_members}` | ERA5 product: reanalysis (default), or ten-member EDA with explicit --member 0..9, on a cadence that is a whole multiple of its three-hourly clock |
| `--era5-provider {cds,arco}` | ERA5 provider: arco (the default) downloads Google's public hourly ERA5 Zarr archive without a key; cds uses Copernicus credentials, and is the default only where a key is present and the public archive does not hold the window yet |
| `--experiment-config TOML` | the experiment TOML the front door will consume |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--fetch-max-connections N` | total engine fetch connections on this box (default 30, or WOOF_FETCH_MAX_CONNECTIONS). Shared across engine processes; use the same cap for every process. File and range widths are clipped to it; receipts record the cap and stream limits. |
| `--fetch-workers N` | how many FILES are in flight at once (default 10; every source but era5, which is a manual CDS retrieval). Bounded per host on top of the pool: NOMADS is capped at 2 in-flight requests and every request still passes the node-wide 2.5 s spacing governor, so concurrency overlaps service time without raising the request rate against a fragile public host. Every file keeps the exact serial verification -- envelope walk, record bar, sha256 -- and one failed file still refuses by name. 1 is the serial transport: a knob, not a workaround. The manifest receipts files, bytes, workers, wall and the effective speedup under 'concurrency' |
| `--force-refetch` | move every existing file in --out aside (nothing is deleted) and re-download this request. The receipts go first -- fetch-manifest.json, SHA256SUMS, the series -- so an interrupted force can never leave a manifest behind claiming payloads it has already replaced; then payloads, .idx indexes, stale parts and anything else in the directory. Files already set aside by an earlier quarantine are left untouched, and subdirectories are yours. Required when re-fetching a different area/cycle into the same --out |
| `--forecast-start-hour K` | every forecast source: the forecast lead the window BEGINS at (default f000, the analysis). --hours stays the window length, so --forecast-start-hour 174 --hours 66 fetches f174..f240 and nothing before it; an experiment whose start_time is cycle+K is then initialized from f{K} with its boundaries from f{K+i}. With --author-front-door-manifest on an already-fetched --out, this authors the manifest over that tail of the existing series instead of re-downloading it |
| `--hours N` | forecast window length: hours 0..N are fetched. gdas is certified for fetch and decode through f009; native mapped GDAS preparation uses the complete pressure ladder and specific humidity. --hours 0 is one analysis on each acquisition route; it is also how a hybrid source's donor is fetched. Forecast preparation still needs at least two forcing times. A window past the cycle's own horizon refuses and names both the horizon and which cycles reach farther |
| `--late-after-minutes MIN` | how far past its scheduled time a lead may be before the fetch stops with exit 75 (default: the source table's posting late_after_minutes) |
| `--manifest-out JSON` | manifest path (default <out>/gfs-input-manifest.json) |
| `--member ID` | ERA5 EDA: required encoded member 0..9. Ensemble routes (gefs, aigefs): which member to fetch (default the control). Member identity is a PATH component for these products, so the files land under their declared upstream-relative paths and `woof-member-prep --inputs` reads the directory as published |
| `--mode {auto,full-file,idx-subset}` | the byte transport. hrrr: 'auto' is the default -- the .idx record subset the preparation reads (about 40 % of the bytes), and the whole object for a file whose .idx is absent, malformed, or provably shorter than the object, each file's line saying which; 'full-file' takes every object whole (--engine rust); 'idx-subset' takes only subsets and refuses rather than degrading when the index cannot carry the selection (--engine rust). gfs/gdas: 'full-file' takes the whole pgrb2.0p25 objects from the S3 archive (either engine); 'idx-subset' takes from those objects only the records the grib-filter asks for, by their .idx byte ranges (an object whose host keeps no index moves whole); omitted or 'auto', the NOMADS grib-filter crop remains the default (the archive's records for a cycle the crop host no longer keeps, and under the hosted AWS policy). A table route whose rows declare a record index (RRFS, HRRR native and pressure, RAP 13 km, GEFS, the ECMWF open-data routes, AIFS, GFS pressure) takes only the records its mapping binds; the others take whole objects; 'auto' is that route's default |
| `--model MODEL` | --source earth2: which NVIDIA Earth-2 model to run through earth2studio (fcn3, sfno, pangu, aurora, fengwu, graphcast, aifs: a row of woof/authorities/earth2-models.v1.json); the forecast and the ERA5 analysis at --cycle are written to --out |
| `--native-extras NAMES\|none` | comma-separated HRRR records beyond the mass, wind and temperature inventory; default OMEGA,QNC,QNI,QNR, HRRR's own vertical velocity and cloud, ice and rain numbers, which an HRRR start carries. They add 8 to 16 percent to the download; none leaves them out, and a start from it has no vertical motion and no numbers |
| `--no-probe` | with --readiness: compute the schedule from the table only and ask no host |
| `--out DIR` | output directory (created; complete files are skipped on re-run) |
| `--p-top-pa PA` | gfs/gdas only: the model top (Pa) the fetched atmosphere must reach. The pressure ladder is extended upward along whatever the live inventory publishes until a level sits at or above it, so --p-top-pa 5000 fetches the 70 and 50 hPa levels the certified 100 hPa ladder stops short of. Omitted, the certified 21-level ladder is fetched exactly as before (a 10000 Pa source top). woof go, run-plan and the desktop pass the config's own [shared].p_top when the certified ladder stops below it. A top the product cannot serve refuses and names the deepest it can |
| `--point LAT,LON` | center point; requires --radius-km |
| `--prefetch CONFIG` | download, side by side, every large first-use file CONFIG's preparation reads (geography, lookup tables, and each domain's high-resolution terrain tiles, land cover and soil), then print what was fetched and how fast; run it on a new machine before the card is needed. Takes no other option; forcing is not part of it |
| `--prepare-only` | Earth-2 sources: run only the CPU stage (weights, CPU model construction, initial conditions, donor) with no GPU, so it can run outside a card lease; the same command with a card then generates from it. Implied when CUDA devices are hidden |
| `--radius-km KM` | half-width of the box around --point |
| `--readiness` | print gpuwm.readiness.v1 for this window on stdout and fetch nothing: exit 0 ready (or nothing to probe), 75 not yet (with expected_ready_at and retry_after_seconds), 2 refused (the window can never start) |
| `--record-profile` | for a table route, fetch the records a packaged mapping binds by the NCEP index |
| `--retrieve` | ERA5: download and validate, which is what every ERA5 fetch does now, with or without this option |
| `--reuse-fetch DIR` | reuse a verified completed generated fetch covering this request before loading its model |
| `--runtime-surface FIELDS` | comma-separated runtime surface fields (e.g. VEGFRA) the start must read from this cycle itself. A field the source table declares but this list omits starts from its recorded fallback when the cycle publishes no record for it; a listed field the cycle does not publish is refused by name |
| `--seed N` | Earth-2 analysis ensembles: the base seed of SeedSequence(N).spawn(members) (default: derived from the row and the cycle; recorded in earth2-run.json) |
| `--source MODEL` | public data source: 20crv3-cf, aifs, aigefs, aigfs, earth2, earth2-ace2, earth2-aida, earth2-aifs, earth2-aifs-ens, earth2-aifs2, earth2-aifs2-ens, earth2-atlas, earth2-atlas-crps, earth2-atlas-si, earth2-aurora, earth2-aurora15, earth2-aurora15-6h, earth2-aurora15-ensemble, earth2-aurora15-ensemble-6h, earth2-corrdiff, earth2-derived-ws10m, earth2-dlesym, earth2-dlwp, earth2-fcn, earth2-fcn3, earth2-fengwu, earth2-fuxi, earth2-fuxi-s2s, earth2-gencast-mini, earth2-graphcast-operational, earth2-graphcast-small, earth2-healda-v2, earth2-interpmodafno, earth2-pangu, earth2-sfno, earth2-stormcast, earth2-stormcast-conus, earth2-ucast, earth2-weathernext-cyclones, earth2-weathernext-cyclones-mini, earth2-weathernext2, earth2-weathernext2-mini, earth2-weathernext2-model2, earth2-weathernext2-model3, earth2-weathernext2-model4, earth2-windgust, ecmwf-ens, ecmwf-open-data, ecmwf-open-data-0p1, era5, gdas, gefs, gefs-reforecast, gefs-reforecast-land, gefs-reforecast-weekly, gefs-v11, gefs-v11-flat, gem-gdps, gem-hrdps, gem-rdps, gfs, gfs-pressure, hafs-a, hafs-b, hrrr, hrrr-ak, hrrr-native, hrrr-prs, icon-d2, icon-eu, icon-global, icon-global-ml, met-office-global, nam, nam218, narr, ncep-r1-seaice, rap, rap-native, rap-native-na, rap13, rrfs, rrfs-ens, rrfs-ens-ak, rrfs-ens-hi, rrfs-ens-pr, rrfs-public, ukv. Registry aliases work too (gdps, ifs, hrrr-wrfprs). A registered source with no public bytes -- the 20CRv3 every-member archive, the generic 'mapped' adapter -- refuses by name and points at `woof prep --source-root` |
| `--source-parameters KEY=VALUE,...` | source table object selectors, such as STORM=14l,DOMAIN=storm |
| `--static-input NPZ` | optional prebuilt static cache (with --static-receipt); omit when the front door builds statics from --geog-root |
| `--static-receipt JSON` | receipt for --static-input |
| `--transport {auto,aws,dwd,ecmwf,gdex,google,msc,ncei,ncei-0p5,ncei-1p0,ncei-2020,nomads,s3,source-coop,spring-2024,summer-2023,winter-2024}` | pin one rung of the source's endpoint ladder. Every NCEP source declares an ORDERED ladder -- the operational server (nomads.hpc.noaa.gov) while it still holds the cycle, the AWS archive behind it -- and the default walks it. Retention decides which rungs are asked: a cycle older than the operational window goes straight to the archive. Throughput decides which one serves: each requested object is HEADed on the archive first and taken there when the archive already has it, because the operational server's head start is spent once both hosts have the same bytes; an object the archive has not caught up with comes from the operational server. A refusal, a 403/503 or a Retry-After moves to the next rung either way. Where a source's ladder carries both hosts they serve byte-identical objects under identical keys, so the choice never changes the data, except for AI-GEFS: NOMADS marks each member with ensemble type 6 where the AWS copy of the same member says 3, the AWS surface files carry an extra surface pressure record, and the AWS pressure-level files are repacked copies whose heights sit within 0.08 gpm of the NOMADS ones. Preparation reads AI-GEFS from either host the same way and derives surface pressure itself on both. Naming a host here is a decision: it skips the probe, disables fall-through, and refuses in that host's own words. A host a source does not carry refuses and lists the ones it does, because for some products the second copy is a DIFFERENT product (see `woof fetch --source aigfs`) |
| `--validate GRIB` | era5 only: validate user-supplied GRIB1 file(s) against what woof ingest expects instead of fetching |
| `--verify-inputs {stamp,full}` | how inputs already on disk are verified: 'stamp' (the default, except on Windows) reuses a file's sha256 without reading it while its device, inode, size, mtime and ctime are identical to the full read that last proved it, and reads it again on any difference; 'full' reads every byte at every check (an audit; slow on a large cycle). Sets WOOF_VERIFY for every stage this command starts; receipts record which ran |
| `--wait-for` | the same as --as-posted, for every source |
| `--wait-for-cycle` | wait for a cycle whose first hours are due more than 24 h from now; without it such a cycle is refused (exit 2) with its date and the wait, since it is most often a typo |
| `--wait-timeout-minutes MIN` | a cap on the whole window, for every source: exit 75 if the window is not all in by then, keeping the fetched prefix |
| `--when-late {stop,previous-cycle}` | what a lead later than its budget does: 'stop' (the default) ends the fetch with exit 75; 'previous-cycle' takes that hour from the newest earlier cycle that holds the same valid time and goes on. The start is never taken from another cycle; posting/earlier-cycle.json names every hour that was |
| `--whole-cycle` | the old rule: --cycle latest is the newest cycle whose final lead is posted, and a named cycle needs its final lead before anything moves |
| `--wif` | stage the SHA-256-verified monthly aerosol climatology in its shared cache before forcing transfer; implied by the native forecast chain when its selected physics needs that dataset |
| `--wps-namelist WPS` | the namelist.wps the front door will consume (e.g. the woof domain output) |
| `--write-cds-request` | ERA5: write the Copernicus request and a script that retrieves it by hand, and download nothing |

## `woof fetch-bridges`

| option | what it does |
|---|---|
| `--artifact NAME` | with --partial, select this artifact (repeatable); renderer launchers also fetch their shared rw_wrfbatch executable |
| `--dest DIR` | stage into DIR instead of this release's own ~/.woof/bridges/<release>-<digest> (woof finds the default on its own; anywhere else needs the per-artifact environment variables) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--from DIR` | stage from a local directory instead of downloading (offline installs): either the bundle archive or the artifacts loose in it, or the bundle archive's own path; verification is identical |
| `--keep-bundle` | keep the verified archive under <dest>/.fetch-bridges after staging (default: remove it) |
| `--list` | print the platform, bundle and per-artifact staged state, then exit without touching the network |
| `--partial` | fetch only missing or stale pinned binaries with HTTP byte ranges, or read them from the local bundle --from or WOOF_BRIDGE_ASSET_URL_BASE names; map assets require a full fetch and servers must support ranges |

## `woof fetch-geog`

| option | what it does |
|---|---|
| `--allow-upstream-drift` | legacy spelling; refused by the native production route because unpinned geography changes prepared fields under the same dataset version |
| `--bundle` | fetch NCAR's single geog_high_res_mandatory.tar.gz (2.8 GB) instead of the per-dataset tarballs and extract the requested datasets from it (fallback; NCAR only) |
| `--config FILE` | resolve only the geography this experiment's domains read; includes selected published static sources. An ArWen Global experiment works too, by path or, with gpuwm-global installed, by its shipped name |
| `--datasets default\|all\|CONSUMER\|NAME,NAME` | which datasets to stage (default keeps the WRF and mesh set; chem-dust opts into the three upstream dust datasets; all selects every pin). A consumer name stands for one door's whole set: 'wrf' is the 8 a regional forecast reads, HRRR's own soil texture included, 'mesh' is what woof mesh needs for the static half of its pair. Use '--datasets wrf' to stage only those 8 (~1.3 GB compressed, ~17 GB unpacked) and leave out the other 6 of the default set (~0.1 GB compressed, ~4 GB unpacked); --list prints the plan's own total for any selection |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--keep-archives` | keep the verified tarballs under <root>/.fetch-geog after extraction (default: remove each one after its datasets validate) |
| `--list` | print the dataset/size/source table and per-dataset staged state, then exit without touching the network (--explain does the same and adds which door needs each dataset and its URL) |
| `--rebuild-soil-temperature` | build soiltemp_era5_1deg from the ERA5 archive again (459 MB read) instead of copying the finished dataset this package carries; the tiles come out the same |
| `--root DIR` | geog root to stage into (default: $GPUWM_WPS_GEOG when set, else $GPUWM_CASE_DATA_ROOT/WPS_GEOG, exactly what woof doctor checks and wizard configs reference) |
| `--soil-only` | with --static-source, stage only the file's soil types, which a domain on another spacing or map projection reads |
| `--source {hf,ncar}` | download host: 'ncar' (default) is the upstream NCAR server (no upstream checksums; the packaged pins are enforced); 'hf' is a byte-for-byte mirror of the same tarballs on Hugging Face (CDN bandwidth, pinned bytes) |
| `--static-source ID` | stage only the published static file of this static-source row (woof/data/static_sources/static-sources.v1.toml), the file a configuration names with [static] source; verified against the row's size and SHA-256 and staged under <root>/static_sources/<ID>/ |
| `--tiles` | with --config: fetch only the tiles under its domains, into <root>/regional, as woof go does by itself; for a computer that goes offline before the run |

## `woof fetch-tables`

| argument | what it does |
|---|---|
| `[CONFIG.toml]` | stage exactly the physics tables and the monthly aerosol dataset this forecast reads, as `woof go CONFIG.toml` would before its forecast, and nothing else (with --from DIR, from that folder). Without it the classic Thompson set is staged, which the default suite below 1 km and strict runs read |

| option | what it does |
|---|---|
| `--cam3-only` | stage only the pinned WRF CAM radiation tables |
| `--cam3-root DIR` | CAM table cache (same as WOOF_CAM_TABLE_ROOT) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--from DIR` | stage from a local directory instead of downloading (offline installs); verification is identical |
| `--ishmael` | stage the three pinned WRF adaptive-habit ice tables |
| `--ishmael-root DIR` | ISHMAEL staging root, otherwise the selected table cache |
| `--ocean` | also stage the 12 NOAA WOA18 monthly mixed-layer-depth files (about 85 MB) the mixed-layer ocean (sf_ocean_physics = 1 or 2) initializes from, SHA-256 verified, into the cache forecasts read (WOOF_OCEAN_CACHE, else <case data root>/ocean), so no forecast fetches them from NCEI at start |
| `--ocean-only` | stage only the ocean climatology and leave the coefficient tables alone |
| `--ocean-root DIR` | stage the ocean climatology into DIR (same meaning as WOOF_OCEAN_CACHE) |
| `--replace-damaged` | with --schemes and --from, replace damaged files only after source pin verification |
| `--schemes FAMILY` | stage only named physics table families, e.g. p3 noah tempo rrtmgp thompson38; see woof.tables |
| `--thompson-fork` | also stage the pinned WRF 3.9 fork Thompson coefficient set (thompson_version = "wrf_39_noaa", the HRRR configurations' tables; 330 MiB) into ~/.woof/tables/thompson-wrf39-noaa: from --from DIR, packaged fork data, an explicitly selected mirror, or the release assets, SHA-256-verified against the packaged pins before install. Runs that select the fork acquire it automatically |
| `--thompson-fork-only` | stage only the fork coefficient set and leave classic tables alone |
| `--thompson-fork-root DIR` | stage fork tables into DIR instead of the selected fork cache |
| `--wif` | also stage QNWFA_QNIFA_SIGMA_MONTHLY.dat (215 MiB), the global monthly aerosol climatology the mp_physics=28 WIF ingest reads (aer_init_opt=1 with wif_input_opt=1), into ~/.woof/wif under the same SHA-256 contract. Opt-in: it is an input dataset, not a coefficient table. Forecast fetches acquire it automatically when selected physics needs it |
| `--wif-only` | stage only the --wif dataset (implies --wif) and leave the coefficient tables alone |
| `--wif-root DIR` | stage the WIF dataset into DIR instead of ~/.woof/wif (same meaning as WOOF_WIF_DATA_ROOT) |

## `woof fire-danger`

| argument | what it does |
|---|---|
| `RUN` | a finished forecast's run folder, or a folder of wrfout files |

| option | what it does |
|---|---|
| `--annual-rain-mm MM` | mean yearly rain for every point (default: the 1991-2020 normals) |
| `--domain N` | the domain to use (default: the finest that stays in place) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--fuel-model {V,W,X,Y,Z}` | NFDRS 2016 fuel model: V grass, W grass-shrub, X brush, Y timber (default), Z slash |
| `--initial-kbdi 0..800` | Keetch-Byram drought index at the start of a new record (default 0, soaked ground) |
| `--no-maps` | write the indices only |
| `--out DIR` | where to write (default: RUN/fire-danger/dNN) |
| `--spacing DEGREES` | distance between points (default: the model's own) |
| `--state STATE.json` | go on from the state.json (or the folder) of an earlier fire-danger run |

## `woof fire-ideal`

| argument | what it does |
|---|---|
| `config` | RunConfig TOML or native namelist.input with --namelist |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--input-directory` | native input files (default: configuration directory) |
| `--namelist` | read native WRF ideal namelist.input |
| `--outdir` | folder for the run's output and receipt (default out/fire-ideal) |
| `--prepare-only` | initialize the complete ideal state and write its receipt |
| `--restart` | restore the byte-exact fire and atmosphere checkpoint |
| `--run-seconds` | model seconds to run (default: the configuration's run length) |
| `--sounding` | native input_sounding (default: input directory) |

## `woof fire-ignition`

| argument | what it does |
|---|---|
| `request` | the fire ignition request JSON (schema gpuwm-fire-ignition-v1) |

| option | what it does |
|---|---|
| `--domain` | the domain number of that experiment that carries the fire grid |
| `--experiment` | take the fire grid and refinement from this experiment configuration |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof fire-static`

| argument | what it does |
|---|---|
| `config` | static REQUEST.json or resolved EXPERIMENT.toml |

| option | what it does |
|---|---|
| `--domain` | experiment domain grid_id; defaults to its only SFIRE domain |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--output` | folder for the fire static files |
| `--receipt` | also write the preparation receipt to this file |
| `--request` | source routes, bound rasters and optional captured observed_perimeter JSON |

## `woof fire-whatif`

| argument | what it does |
|---|---|
| `scenarios` | what-if scenario TOML (schema woof-fire-whatif-v1) |

| option | what it does |
|---|---|
| `--compare-only` | compare the runs already in --outdir |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--outdir` | one directory per scenario plus whatif.json and whatif.nc |
| `--prepare-only` | write and check the scenario plans and configs, run nothing |
| `--rerun` | run scenarios that already completed again |

## `woof go`

`--no-memory-gate` is the only escape from the pre-fetch memory gate.  The gate runs before the chain downloads anything, and on a box whose card it cannot see it declines to refuse rather than blocking a run that would have worked.

| argument | what it does |
|---|---|
| `[CONFIG]` | an experiment TOML or stock WRF directory; the source and domain tree choose the preparation route |

| option | what it does |
|---|---|
| `--accept-licence LICENCE` | explicitly accept a model row's exact restricted/unresolved weight licence; repeat for multiple licences |
| `--allow-shared-gpu` | admit shared-card WRF-input execution through the existing memory gate |
| `--arwen-plus` | EXPERIMENTAL: WOOF-ArWen+, the fused fast paths, on every domain whose configuration they hold; a run they hold no part of is refused by name before anything is fetched (docs/arwen-plus.md). The same as ARWEN_PLUS=1 |
| `--benchmark` | with --wrfinput: record forecast timing without products or postforecast verification |
| `--bound-config CONFIG` | _(accepted, but not listed by --help)_ |
| `--branch-from PARENTS` | branch members from saved checkpoints in a parent-list JSON |
| `--branch-hours` | with --branch-from: forecast hours after each parent checkpoint (default 1) |
| `--branch-surface` | with --branch-from: also apply the WoFS seeded soil-moisture and SST draws after restore |
| `--card` | target card for domain sizing and tiled execution, e.g. 16gb |
| `--cards all\|0,1` | cards the ensemble's members run on: all visible cards or visible ordinals |
| `--center LAT,LON` | regional domain center; with no CONFIG, makes a 3 km domain there and runs one forecast on it, or an ensemble when --members or woof ensemble asks for one |
| `--checkpoint-at WRF_TIME[,WRF_TIME...]` | keep selected scheduled WRF-input checkpoints (WRF valid times or end) |
| `--child-strip I,J,NX,NY,RATIO[,WIDTH]` | save a perimeter strip for an offline child. --met-em writes for active direct nests by default. Use off to disable. Use one-based parent starts and child mass-cell counts, 'namelist' for direct children of d01, or a separate namelist.input path. Repeat for siblings. |
| `--cycle YYYY-MM-DDTHH\|latest` | download routes only: run the config at this cycle; wins over the config's [fetch] cycle the way --transport does. The config is re-timed (start time, delayed nests, namelists) into <outdir>/cycles/<cycle>/; latest is resolved once, under the run's posting rule (as posted: the newest cycle whose start needs are posted) |
| `--cyclone-products JSON` | JSON common_grid and optional grid_id/products; ordinary go accumulates max-wind, gust, min-pressure and track at every committed step |
| `--data-dir DIR` | download routes only: use the files in DIR that match this run and download the rest, instead of the automatically managed request cache. A file there is never moved: one that does not match is named, and this run's files go in a request-* folder in DIR |
| `--devices N` | resident slab count; replaces [devices] count |
| `--dry-run` | validate the route and show how to launch it; fetch and run nothing |
| `--edge-advect-minutes MIN` | Experimental for WRF inputs, off by default. Advect vapor, potential temperature and winds along edges. MIN must divide each interval. In a 3 km test, 15 min shortened a 209 km rain band to 166 km. |
| `--edge-hold KM` | Hydrometeor envelope in km (0 keeps the linear table). With WRF inputs, opt into linear GPUWM wrfbdy hydrometeor tables. Prepare them with lbc_hydrometeor_envelope_km = 0. Experimental Morrison handover derives missing number tables in correct mode. Without the flag WRF inputs retain flow-dependent condensate. |
| `--ensemble-seed` | the member seed root; the same root and start time draw the same members |
| `--era5-provider {arco,cds}` | ERA5 provider for an ERA5 start: arco reads Google's public hourly ERA5 archive without a key, cds uses Copernicus credentials (default: arco; cds when a Copernicus key is present and the public archive does not hold the window yet) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--extent-km` | domain width when creating a domain (default 900 km) |
| `--family-weights ai=0.5,physics=0.5` | family probability masses, must sum to 1; defaults to member shares |
| `--geog-root DIR` | override the geography tree (default: the config's [case_data].geog_root or [static].geog_root, otherwise the staged WPS_GEOG tree) |
| `--gpu-uuid` | WRF inputs: select the supervised worker GPU |
| `--grib2` | write native surface and pressure-level GRIB2 as each frame lands, then <run>/grib2-grib2.zip |
| `--health-debug` | WRF inputs: write detailed health diagnostics |
| `--history-compression {deflate,none}` | history frame storage: deflate (default; lossless NetCDF-4, the same values in about a third of the disk) or none (classic CDF-2). Also GPUWM_HISTORY_COMPRESSION |
| `--history-interval SECONDS` | history frame interval when creating a generated-source domain |
| `--hosts HOST:CARDS,...` | EXPERIMENTAL: run the [devices] split's ranks on several machines, e.g. hostA:0-7,hostB:0-7: one rank per card listed, the first host is this one, the others are started over ssh with the same command and need the same installation and inputs at the same paths and NCCL (nvidia-nccl-cu13); replaces [devices] count and ids |
| `--hours` | forecast duration when creating a domain (default 3 h) |
| `--hydro on\|off\|SETTINGS.toml` | hydro is opt-in: --hydro on couples NextGen hydro wherever a hydrofabric covers the domain; a TOML file selects settings; without it the forecast has no hydro |
| `--icechunk-delete-after-commit` | delete each history frame once the store has committed it, so the disk holds only the export's backlog; the model waits for space when the disk runs low (same as [output] icechunk_delete_after_commit) |
| `--icechunk-store URL` | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |
| `--init` | initial UTC analysis/cycle, YYYY-MM-DDTHH or latest (default with --center: --cycle, else latest) |
| `--initial-inputs JSON` | a separate packaged analysis for the initial state (woof prep --initial-inputs); the fetched source still supplies every lateral boundary, and the forecast starts at the preparation head while the later boundary times are built |
| `--keep-checkpoints N` | how many complete checkpoint sets the run keeps in its folder (default 1, enough to resume); 0 keeps every hourly set, which a later branch or downscale from an earlier checkpoint needs |
| `--keep-member-files` | also keep every member's full history files; without it an ensemble keeps each member's surface fields and any-point column store |
| `--lake-ice {observed,wps}` | lake ice of the start: observed freezes lakes the IMS daily analysis sees frozen, fetched only when a domain has lakes (default; HRRR and RRFS keep their own ice and ask it only for lakes they hold below freezing without ice); wps keeps the source's ice and fetches nothing. Written as [ingest] lake_ice |
| `--lake-state {auto,forcing,glsea,era5-land,era5,acspo-l3s,acspo-l3s-na,observed,stated}` | WRF and met_em inputs: where the lakes start from at a cold start: auto (default) requests the analysis of an automatic source that covers the domain's lakes (the NOAA GLERL Great Lakes analysis), forcing keeps the input files' own lake surface and requests nothing, or a source-table row by id |
| `--lake-state-path FILE` | WRF and met_em inputs: the acquired CF NetCDF file a --lake-state row reads, for a row with no download address |
| `--lakes {clm,ic,off}` | opt-in lakes (clm is recommended where lakes matter, but not for Great Lakes lake-effect snow; see docs/lakes.md): clm = WRF's CLM lake model with WPS bathymetry, lakes started from GLSEA where it covers and ERA5's FLake state elsewhere; ic = that initial state only; off = the defaults |
| `--late-after-minutes MIN` | download routes only: how far past its scheduled time a lead may be before the run stops with exit 75; wins over the config's [fetch] late_after_minutes and the source row's budget |
| `--levels` | model levels when creating a domain (default 49) |
| `--live-products-width` | Accepted for compatibility. This option has no effect on this command. |
| `--max-lag-hours` | oldest lagged cycle (0 disables lags) |
| `--mcica-seed-mode {pressure,cell}` | RRTMG McICA seeding: pressure (default, upstream) or cell, a fixed hash of column id and radiation call time for `woof grad` finite-difference and ensemble legs (docs/grad.md); not upstream physics |
| `--member ID` | select one generated source trajectory; fetch accepts member lists |
| `--member-sharing {auto,mps,contexts}` | with --branch-from: how co-resident checkpoint branches share a card: a private MPS controller for this launch, or one CUDA context per member (default auto: MPS where the controller exists) |
| `--members N` | make an N-member ensemble with aggregate products |
| `--members-per-card auto\|N` | most members at once on each card (default auto: as many priced members as the card's free memory holds; two for a roster, up to 4 for checkpoint branches) |
| `--native-shared-gpu` | with --wrfinput: proceed on a shared GPU |
| `--nest-at LAT,LON[@TIME]` | spawn a storm-following nest at this point (at TIME, an ISO time or seconds into the run; default the first step); repeatable |
| `--nn NN.toml` | opt-in neural-network column physics from the [nn] table of this TOML file (docs/nn-physics.md); mode = "tap" records a scheme's inputs and tendencies as training data and leaves the forecast unchanged; "residual" and "replace" apply a column model, which makes the run not WRF-identical |
| `--no-memory-gate` | skip the before-launch memory check that refuses a configuration whose binding phase cannot fit this card's free VRAM, and the forecast runner's own check of the same envelope; a model state too big to build at all is still refused |
| `--no-probe` | with --readiness: compute the schedule from the source table only and ask no host |
| `--no-skeb, --skeb` | stochastic kinetic-energy backscatter in every member (WRF's SKEBS; overrides [ensemble.stochastic] skebs; default: the config's, else on when members repeat a run with small changes) |
| `--no-soundings` | write no sounding store (<run>/columns) while the forecast runs, which otherwise takes a quarter of the CPU cores each hour; `woof soundings RUN` still draws from the histories afterwards. Also WOOF_COLUMNS=off and, in a run plan, run_options.columns = false |
| `--no-sppt, --sppt` | stochastically perturbed parameterization tendencies in every member (WRF's SPPT; overrides [ensemble.stochastic] sppt; default: the config's, else on when members repeat a run with small changes) |
| `--no-supervise` | WRF input directories only: integrate in this process under an existing device reservation |
| `--no-surface-fill` | disable fill soil/SST perturbations |
| `--no-verify-visuals` | skip postforecast observation verification; the physical run is unchanged (also WOOF_VERIFY_VISUALS=0) |
| `--no-wrf-hydro-gpu-exchange, --wrf-hydro-gpu-exchange` | on hex, run --wrf-hydro's conservative cell <-> LSM grid exchange on the GPU (the default on a GPU backend; the host route's words); --no-wrf-hydro-gpu-exchange keeps it on the host |
| `--nudging {off,spectral,grid}` | relax toward prepared source analyses; spectral keeps only the configured large-scale modes |
| `--outdir DIR` | output root for one timestamped run folder per launch, with forecast files, pictures and diagnostics (default <config-stem>-go beside the config); an existing run-... folder is used directly |
| `--output-config TOML` | Read [output] formats and icechunk_store from TOML; CLI values override it |
| `--output-format FORMATS` | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |
| `--physics-arms {fill,all,off}` | physics diversity in a created ensemble: fill (default) gives the members added beyond the real source trajectories the documented physics arms in turn; all gives every member an arm in turn; off keeps the config's own physics on every member |
| `--prepare-only` | fetch and stream prepared inputs without starting a forecast; its disk check admits the download and the preparation, and says beside them what the forecast from them will write |
| `--prepared-root DIR` | run this existing prepared bundle without fetch or preparation; add --restart to continue its checkpoint |
| `--prepared-store DIR` | EXPERIMENTAL (recipe and roster ensembles): with --prepare-only, publish each prepared member into DIR once per preparation binding; without it, restore every member DIR holds and prepare only the rest |
| `--prepared-store-restore {copy,move}` | how a restored member leaves the store: copy (default; the store is unchanged) or move (the entry is renamed into this run; for a store staged for one order) |
| `--products LIST` | which products the render stage draws: a comma-separated list of names, 'standard' (the default: about thirty maps a forecaster opens first), 'all' (every map the files can draw), or 'none' to stop after the forecast. The same spelling `woof render --products` takes |
| `--publish-cmd COMMAND` | optional delivery command; manifest JSON on stdin, no shell (default: off) |
| `--publish-root DIR` | local static web root (default: run output/www) |
| `--readiness` | print gpuwm.readiness.v1 for the config's fetch window on stdout and run nothing: exit 0 ready, 75 not yet, 2 refused |
| `--readiness-fold` | Accepted for compatibility. This option has no effect on this command. |
| `--recipe {wofs,time-lagged,multi-model,surface-state,member-roster}` | take each ensemble member from a real source trajectory: time-lagged runs earlier cycles of the config's own source over the same window, multi-model runs the trajectories --trajectories lists, surface-state runs seeded soil moisture scales and SST offsets from [ensemble.perturbation], member-roster runs named land and fixed surface arms from [ensemble.member_variants] |
| `--restart CHECKPOINT` | continue an existing checkpoint into fresh output; a checkpoint woof go wrote resumes, under the config the run was launched with, from the prepared bundle and WPS namelist its run folder records; other prepared-cache checkpoints also need --prepared-root. go keeps only the newest checkpoint set unless launched with --keep-checkpoints N (0 keeps every set) |
| `--restart-from WRFRST` | WRF inputs: start from native WRF restart state |
| `--restart-roster JSON` | continue the exact original members from a durable ensemble restart roster |
| `--resume-ensemble RUN` | retry unfinished checkpoint branches in RUN; preserve completed members and failed attempts |
| `--roster ROSTER.json` | EXPERIMENTAL: run the regional rows of a gpuwm.roster.v1 member roster as this ensemble's members (implies --recipe member-roster): a roster file, or a shipped table's name (storm-scale-N, N up to 64) stamped with this config's start, area and length |
| `--roster-donor donor.json` | a prepared gpuwm.donor-fields.v1 store for the roster's anomaly rows (default: fetched beside the expanded config) |
| `--roster-rows ID,ID` | only these regional rows of --roster (default: every regional row) |
| `--rrtmg-variant {rte-rrtmgp,rrtmg_legacy}` | WRF inputs: which scheme runs where the namelist asks for radiation 4 (RRTMG): rrtmg_legacy, the default, is WRF's own RRTMG; rte-rrtmgp is the newer RTE+RRTMGP, whose fluxes differ from WRF's. RTE+RRTMGP's radiation call costs about a third of RRTMG's (0.05 s against 0.16 s on a 251 x 201 x 50 grid) |
| `--run-seconds` | shorten a --wrfinput forecast inside its boundary coverage |
| `--run-stamp {on,off}` | put this run's forecast files, pictures and diagnostics in its own timestamped folder under --outdir (default on): --outdir/run-<YYYYMMDD>-<HHMMSS>Z_i<YYYYMMDD><HHMM>Z/ (launch instant UTC, then the model initialisation time; the _i part is omitted when the run's init time cannot be read). Successive runs of one configuration then never overwrite or interleave each other. 'off' writes straight into --outdir, which is what releases up to 2.4.1 did; it is kept only for a consumer still written against that and is a workaround, not a supported alternative |
| `--scale PRODUCT=MIN:MAX[:STEP]\|PRODUCT=standard` | draw PRODUCT on a fixed colour scale, in the units its colour bar shows: PRODUCT=MIN:MAX (about 20 bands), PRODUCT=MIN:MAX:STEP, or PRODUCT=standard for its standard scale with nothing fitted (all=standard: every product). Repeat for more products, e.g. --scale 2m_temperature=25:55:1. Without it a map whose scale follows its field is held, for the whole run, on the scale its first frame set (<run folder>/colour-scales) |
| `--section lat,lon,lat,lon\|FILE.json` | the line the vertical-section products (xsec:<fill>[/<overlay>...] in --products) are cut along, the same value `woof render --section` takes; a JSON file gives {start, end} or a {points, extend_km} polyline. Spell a line that starts with a minus sign as --section=-33.9,151.2,-34.1,151.3. An xsec: product with no line is refused before anything is fetched |
| `--smoke` | turn on HRRR-Smoke (transported smoke, its radiative feedback, RAVE fires); with 2.9.4 a full-CONUS step on 8 RTX 5090 cards took 3.50 s with it against 0.295 s without (not timed since) |
| `--smoke-radiation {on,off}` | explicit transported aerosol radiation feedback: on selects live SW/LW optics instead of aerosol climatology and shortwave-only smoke; off disables live feedback. Requires active optical mass rows; omitted preserves the recipe. See docs/solar-products.md |
| `--soil-source` | WRF inputs: original met_em and Vtable directory for soil recovery |
| `--source SOURCE[:N],...` | with a CONFIG that names no source, as woof import-namelist writes it: take the weather from this one, at the configuration's own start, length and area. With --center and no CONFIG: run one 3 km forecast from this source (left out, the newest HRRR cycle inside HRRR's area and GFS elsewhere). With --members N, a SOURCE:N count or mixture, or woof ensemble: a 3 km WoFS-shape ensemble, mixed family counts summing to --members; eligible registry ids: hrrr, hrrr-prs, gem-gdps, gem-hrdps, gem-rdps, icon-global, icon-global-ml, icon-eu, icon-d2, hrrr-ak, gfs, gfs-pressure, hafs-a, hafs-b, gdas, gefs-v11-flat, gefs-reforecast, gefs-reforecast-weekly, gefs-v11, gefs, aigfs, aigefs, ecmwf-open-data, ecmwf-open-data-0p1, ecmwf-ens, aifs, met-office-global, ukv, earth2, earth2-fcn3, earth2-sfno, earth2-pangu, earth2-aurora, earth2-fengwu, earth2-aifs, earth2-fuxi, earth2-stormcast, earth2-atlas, earth2-atlas-si, earth2-aifs2, earth2-aifs-ens, earth2-aifs2-ens, earth2-aurora15, earth2-aurora15-6h, earth2-aurora15-ensemble, earth2-aurora15-ensemble-6h, earth2-gencast-mini, earth2-weathernext2, earth2-weathernext2-model2, earth2-weathernext2-model3, earth2-weathernext2-model4, earth2-weathernext2-mini, earth2-weathernext-cyclones, earth2-weathernext-cyclones-mini, earth2-ucast, earth2-graphcast-operational, earth2-graphcast-small, earth2-stormcast-conus, earth2-atlas-crps, earth2-healda-v2, earth2-aida, rap-native, hrrr-native, nam218, rap, rap13, rap-native-na, nam, rrfs, rrfs-ens, rrfs-ens-ak, rrfs-ens-hi, rrfs-ens-pr, rrfs-public, era5, era5-l137, 20crv3, 20crv3-cf |
| `--spacing-km` | grid spacing when creating a domain (default 3 km) |
| `--stage-only STAGE` | Accepted for compatibility. This option has no effect on this command. |
| `--stages` | with --dry-run: also print the plan's notes and each stage's command line |
| `--start-over` | start at hour 0 even when the last run of this configuration stopped on a late source and left a checkpoint; without it, that run is continued from its checkpoint |
| `--static-cache-key` | Accepted for compatibility. This option has no effect on this command. |
| `--static-cache-root` | Accepted for compatibility. This option has no effect on this command. |
| `--storm-center LAT,LON` | vitals/tracker storm center in degrees |
| `--storm-merge SOURCE` | inner-core donor source; opt-in balanced initialization |
| `--storm-merge-grid SOUTH,WEST,DEGREES,NX,NY` | initialization lattice; background is resampled before insertion |
| `--storm-merge-input FILE` | a donor source file (repeatable; required with --storm-merge): the files the donor source's ordinary fetch writes |
| `--storm-merge-into-member` | the background is one ensemble member and the donor a deterministic core: each member takes the same inner core and keeps its own environment |
| `--storm-merge-perturb-member K/N` | TC-VP1: member K of an N-member ensemble takes its own balanced perturbation of the merged core (intensity, RMW, position) drawn from the packaged table |
| `--storm-merge-perturb-row ROW` | row of woof/data/tc/vortex_perturbation.json (default: default) |
| `--storm-merge-perturb-table TABLE.json` | a vortex perturbation table other than the packaged one |
| `--storm-merge-perturb-vitals VITALS.json` | tc-vitals/1 document (rw_tc_vitals) whose record at the initial time centres the draws |
| `--storm-merge-radius-km` | radius around --storm-center inside which the donor core replaces the background whole (default 150 km) |
| `--storm-merge-supplement ROLE=FILE` | a supplementary donor file under the role its packaged composition names (repeatable) |
| `--storm-merge-width-km` | width of the ring outside that radius over which the donor blends smoothly into the background (default 150 km) |
| `--storm-nests N\|auto\|off` | storm-following fine nests that spawn on their own: N dormant slots (or 'auto', priced from the card's free memory) watch the parent's 2-5 km updraft helicity, each nest follows its storm and stops when it decays, merges or leaves the domain. Overrides the config's [storm_nests] slots; 'off' removes the automatic slots (docs/storm-nests.md) |
| `--strip-child-dt SECONDS` | align the strip to an independent child step (decimal or fraction, e.g. 4/3) |
| `--strip-point LAT,LON,NX,NY,RATIO` | save a strip centred like downscale --point with a fixed --child-size |
| `--strip-start-seconds` | start strip output this many seconds after the parent starts |
| `--strip-steps` | write every N parent steps (default fits the remaining forecast in intervals up to 60 s, minimum one step; on a variable clock N counts the configured step) |
| `--supplement ROLE=PATH` | explicit preparation donor; repeat for multiple files. HRRR accepts PMSL=GRIB inside --data-dir and binds its bytes in the preparation source manifest |
| `--thompson-version {wrf_461,wrf_44}` | WRF inputs: classic Thompson generation; default: the one the files' producer TITLE names |
| `--tiles {off,auto,on}` | [tiles] mode for this launch's forecast: 'auto' streams a domain the card cannot hold through host memory, 'on' always streams, 'off' runs resident. A prepared bundle (--prepared-root, --restart) takes it as an execution control, never into its hash-bound config; a fetching launch runs a copy of the config with the mode re-stated, as --cycle does |
| `--trajectories FILE` | the multi-model member list: a JSON or TOML file of {source, cycle[, member]} entries, one per member (selects --recipe multi-model) |
| `--transport {auto,aws,dwd,ecmwf,gdex,google,msc,ncei,ncei-0p5,ncei-1p0,ncei-2020,nomads,s3,source-coop,spring-2024,summer-2023,winter-2024}` | download routes only: pin the fetch stage to one host of the source's endpoint ladder, the value `woof fetch --transport` takes; wins over the config's [fetch] transport, and the plan says which it used |
| `--units {auto,us,metric}` | the units of every map: us (F, inches), metric (C, mm, cm of snow), or auto (default): US units for a run in the United States and metric units everywhere else. Wind stays in knots |
| `--verify-inputs {stamp,full}` | how inputs already on disk are verified: 'stamp' (the default, except on Windows) reuses a file's sha256 without reading it while its device, inode, size, mtime and ctime are identical to the full read that last proved it, and reads it again on any difference; 'full' reads every byte at every check (an audit; slow on a large cycle). Sets WOOF_VERIFY for every stage this command starts; receipts record which ran |
| `--vortex-init {off,relocate}` | TC initial vortex: relocate = relocation and intensity correction toward TC vitals |
| `--vortex-size-change-limit FRACTION` | largest RMW change of one relocation (default 0.15, the published per-cycle bound) |
| `--vortex-vitals VITALS.json` | tc-vitals/1 document (rw_tc_vitals) holding the record at the initial time |
| `--vram-gib` | card memory in GiB for domain sizing and tiled execution |
| `--wait-for-cycle` | download routes only: wait for a cycle whose first hours are due more than 24 h from now; without it (or the config's [fetch] wait_for_cycle = true) such a cycle is refused with its date and the wait, since it is most often a typo |
| `--warm-kernels` | Accepted for compatibility. This option has no effect on this command. Automatic warm-up is controlled separately by `WOOF_KERNEL_PLAN`. |
| `--waves {on,off}` | couple spectral ocean waves on the parent grid (default off) |
| `--waves-options JSON` | wave source_pack, nf, nd, coarsening, interval_seconds, render_interval_seconds, roughness_feedback and stations |
| `--when-late {stop,previous-cycle}` | download routes only: what a lead later than that does. 'stop' (the default) stops the run with exit 75, and the same command goes on from there once the lead posts. 'previous-cycle' finishes: the hour's edges come from the newest earlier cycle that holds it; also on the command that goes on with a stopped run. Wins over the config's [fetch] when_late |
| `--whole-cycle` | download routes only: the fetch stage waits for the whole cycle (the old rule) instead of taking each lead as it posts; wins over the config's [fetch] as_posted |
| `--wind-amplitude` | fill uniform U/V amplitude in m/s; 0 disables it |
| `--wind-farms uswtdb\|TABLE\|off` | opt-in Fitch turbine drag and TKE from USWTDB or a WRF/JSON turbine table |
| `--wps-namelist PATH` | with --prepared-root: the exact WPS authority required by a single-domain portable bundle |
| `--wrf-hydro HYDRO.NAMELIST` | couple WRF-Hydro's routing (the opt-in under optional/wrf_hydro, WOOF_ENABLE_WRF_HYDRO=1) to the LSM as WRF built with WRF_HYDRO does, from this hydro.namelist; distinct from --hydro (NextGen) |
| `--wrf-hydro-output DIR` | where --wrf-hydro writes frxst_pts_out.txt and its CHRTOUT/RTOUT files (default: wrf_hydro_output in the working directory) |
| `--wrf-hydro-version {wrf_481,wrf_471}` | the WRF-Hydro tree --wrf-hydro follows: wrf_481 (WRF 4.8.1's hydro/, the default: a reservoir reach on Route_Link reaches passes its outflow downstream) or wrf_471 (WRF 4.7.1's, which overwrites that outflow with zero) |
| `--wrfinput DIR` | run a stock real.exe directory containing namelist.input, wrfinput_d0N and wrfbdy_d01 through the shared WRF forecast route |

## `woof go-job`

| argument | what it does |
|---|---|
| `JOB` | a woof.go-job.v1 job document, or a woof.go-job-list.v1 list (or JSON array) of jobs indexed by --index; a path or an s3://, gs://, https:// or file:// URL |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--index N` | which entry of a job list to run (0-based; default $AWS_BATCH_JOB_ARRAY_INDEX, else $WOOF_WORKER_INDEX) |
| `--output-prefix URL` | store prefix for a job without icechunk_url: URL/<job_id>.icechunk (default $WOOF_ENERGY_OUTPUT_URL) |
| `--result PATH` | where the woof.go-job.result.v1 JSON is written (default WORKDIR/result.json); it is also printed on stdout |
| `--workdir DIR` | where inputs are staged and woof go runs (default $WOOF_SCRATCH/go-job/<job_id>, else ./go-job-<job_id>) |

## `woof go-job-push`

| argument | what it does |
|---|---|
| `LOCAL_DIR` | the folder whose files are pushed |
| `PREFIX` | where they go: s3://BUCKET/PREFIX, gs://BUCKET/PREFIX or file:///DIR |

| option | what it does |
|---|---|
| `--dry-run` | print the manifest and upload nothing |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof grad`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof hex`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof hf-fetch`

| argument | what it does |
|---|---|
| `target` | Earth-2 model row or hf://[datasets/]<owner>/<repo>[@revision][/path] |

| option | what it does |
|---|---|
| `--accept-licence LICENCE` | explicitly accept a model row's exact restricted/unresolved weight licence; repeat for multiple licences |
| `--cache` | cache root (default WOOF_HF_CACHE or ~/.cache/woof/hf) |
| `--connections` | parallel HTTP connections, 1..30 (default 30) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof hiresw`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof hiresw post`

| option | what it does |
|---|---|
| `--cycle` | YYYYMMDDHH, the run start |
| `--domain {conus,ak,hi,pr}` | the HiresW domain of that run: conus, ak, hi or pr |
| `--dt` | model time step in s (default: the wrfout DT) |
| `--hours` | last forecast hour to write (default 48) |
| `--jobs` | hours written at once |
| `--no-extras` | leave out the five records rw_rrfs_upp writes (LFTX, PLI, 4LFTX, HINDEX, ABSV) |
| `--out` | folder for the product files and their requests |
| `--run` | the run folder `woof go ROW --grib2` wrote |
| `--table` | the product table the files are written from (default: the bundled hiresw_arw.json) |
| `--threads` | cores each hour uses (default all) |

## `woof hiresw run`

| option | what it does |
|---|---|
| `--cycle` | YYYYMMDDHH, the run start (00, 06, 12 or 18 UTC) |
| `--domain {conus,ak,hi,pr}` | the HiresW domain: conus, ak, hi or pr |
| `--dry-run` | write the config and print the plan; fetch and run nothing |
| `--hours` | run length in hours (default 48, NCEP's own) |
| `--out` | folder for the configuration, the run and the product files |

## `woof href`

| option | what it does |
|---|---|
| `--cycle` | YYYYMMDDHH, 00, 06, 12 or 18 UTC |
| `--device` | card number |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--hours` | forecast hours, FIRST-LAST (default 1-48) |
| `--local-root` | folder of members made on this machine, such as `woof hiresw run --out` |
| `--members A,B` | member rows (default HRRR and RRFS v1, the newest run and an older one of each; with --local-root every row) |
| `--out` | products go to OUT/href.YYYYMMDD/ensprod |
| `--work` | where the members' records are kept (default OUT/work) |

## `woof hubwind`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof hubwind catalog`

Takes no options of its own.

## `woof hubwind fetch-observations`

| option | what it does |
|---|---|
| `--date` | UTC YYYY-MM-DD |
| `--network {noaa_bao_100m,noaa_bao_300m}` | the tall-tower observation row to fetch, as hubwind catalog lists it |
| `--out` | folder the day's tower file is downloaded to |

## `woof hubwind products`

| option | what it does |
|---|---|
| `--request` | the native hubwind JSON request to run |

## `woof hydro`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof hydro ahead`

| argument | what it does |
|---|---|
| `config` | the experiment configuration that woof go will launch with --hydro on |

Takes no options of its own.

## `woof hydro calibrate`

| argument | what it does |
|---|---|
| `request` | the calibration request JSON |

| option | what it does |
|---|---|
| `--device` | the card to run on (default 0) |

## `woof hydro demo`

| argument | what it does |
|---|---|
| `[example]` | which demo (default: %(default)s) |

| option | what it does |
|---|---|
| `--cycle YYYY-MM-DDTHH` | another start than the demo's own |
| `--data-dir` | accepted and not read: river data lies in woof's own data folder |
| `--device` | the card to run on, by its CUDA number |
| `--dry-run` | show the plan; download and run nothing |
| `--hours` | another length than the demo's own |
| `--outdir` | parent folder; every run gets its own |
| `--prepare-only` | build the river network and stop before the forecast |
| `--seconds` | as --hours, rounded up to whole hours |
| `--source` | another forecast source than the demo's own |
| `--strict-numerics` | run in strict numerics; fast is the default |
| `--vram-gib` | size the forecast for a card of this memory |

## `woof hydro fabric`

| argument | what it does |
|---|---|
| `config` | JSON with geopackage, output, data_license and optional grid/subset |

Takes no options of its own.

## `woof hydro forcing`

| argument | what it does |
|---|---|
| `request` | JSON naming source or explicit source_profile/profile_row |

Takes no options of its own.

## `woof hydro init-state`

| option | what it does |
|---|---|
| `--date` | forecast start, e.g. 2023-01-01T00:00:00Z |
| `--fabric` | HYDRO-WORLD contract GeoPackage |
| `--outdir` | folder for the initial state files and init-run.json |
| `--params` | CFE parameter row file when the fabric has no model_attributes |
| `--source` | row in init-state-sources.v1.json |
| `--spinup-days` | days of CFE spin-up before the forecast start (default 0, none) |

## `woof hydro prepare`

| argument | what it does |
|---|---|
| `config` | JSON with geopackage, output, data_license and optional grid/subset |

| option | what it does |
|---|---|
| `--cell-overlap` | transpose sealed catchment intersections onto an exact terrain grid |

## `woof hydro products`

| option | what it does |
|---|---|
| `--request` | the products request JSON: saved history, hydrofabric and products to draw |

## `woof hydro retrospective`

| option | what it does |
|---|---|
| `--cache` | Capture immutable compressed archive objects |
| `--candidate` | arwen.point-flow.v1 candidate JSON |
| `--end` | Last sample UTC, inclusive |
| `--mapping` | Explicit archive_feature_id/candidate_feature_id mapping rows JSON |
| `--output` | Output directory; repeated runs retain results in a new run subfolder |
| `--request` | Complete archive request JSON |
| `--source` | the archive row in the source table to compare against (default nwm-v3-conus) |
| `--source-table` | the archive source table JSON (default: the bundled reach-archives.v1.json) |
| `--start` | First sample UTC, inclusive; omit with --end to inspect coverage |
| `--store` | Local captured archive for offline replay |
| `--workers` | Bound Rust task concurrency, default available CPU cores |

## `woof hydro run`

| argument | what it does |
|---|---|
| `config` | the prepared NextGen settings file |

| option | what it does |
|---|---|
| `--device` | the card to run on (default 0) |
| `--outdir` | folder for the products and restart files |
| `--restart` | a restart file from an earlier run to continue from |
| `--seconds` | model time to run, a whole number of the realization's hydro intervals |

## `woof hydro verify-usgs`

Takes no options of its own.

## `woof hydro verify-usgs compare`

| option | what it does |
|---|---|
| `--label` | the name the prediction is shown under |
| `--observations` | the observed flows JSON |
| `--out` | folder for comparison.json and the hydrograph pictures |
| `--prediction` | the predicted flows JSON |

## `woof hydro verify-usgs describe`

| option | what it does |
|---|---|
| `--out` | folder for stations.json; stations already in it are kept and skipped |
| `--source` | the source row in the gauge table (default usgs-continuous) |
| `--table` | the gauge table: sources, layouts, stations and matching rules (default: the bundled usgs_table.json) |

## `woof hydro verify-usgs discover`

| option | what it does |
|---|---|
| `--bbox` | the box to search, MINLON,MINLAT,MAXLON,MAXLAT |
| `--out` | the new gauge table JSON to write, with the stations found |
| `--source` | the source row in the gauge table (default usgs-continuous) |
| `--table` | the gauge table: sources, layouts, stations and matching rules (default: the bundled usgs_table.json) |

## `woof hydro verify-usgs fetch`

| option | what it does |
|---|---|
| `--end` | last time to fetch, RFC 3339 with its offset; after --start |
| `--out` | folder for observations.json, stations.json and the fetch receipt |
| `--source` | the source row in the gauge table (default usgs-continuous) |
| `--start` | first time to fetch, RFC 3339 with its offset, such as 2024-01-01T00:00:00Z |
| `--table` | the gauge table: sources, layouts, stations and matching rules (default: the bundled usgs_table.json) |

## `woof hydro verify-usgs import`

| option | what it does |
|---|---|
| `--files` | a JSON list of the files (CSV, JSON or NetCDF) to import |
| `--layout` | the layout row in the gauge table that reads these files |
| `--out` | folder for hydrographs.json and import.json |
| `--table` | the gauge table: sources, layouts, stations and matching rules (default: the bundled usgs_table.json) |

## `woof hydro verify-usgs match`

| option | what it does |
|---|---|
| `--fabric` | the hydrofabric GeoPackage whose reaches the gauges are matched to |
| `--out` | folder for matches.json, gauges.json and match.json |
| `--stations` | the station records JSON, as fetch or describe writes it (stations.json) |
| `--table` | the gauge table: sources, layouts, stations and matching rules (default: the bundled usgs_table.json) |

## `woof hydro verify-usgs match-check`

| option | what it does |
|---|---|
| `--fabric` | the hydrofabric GeoPackage whose own gauge links are the check |
| `--matches` | the matches.json that match wrote |
| `--out` | the check report JSON to write |

## `woof hydro verify-usgs observations`

| option | what it does |
|---|---|
| `--observations` | the observed flows JSON to draw |
| `--out` | folder for the observed hydrographs and observed.json |

## `woof hydro verify-usgs replay`

| option | what it does |
|---|---|
| `--expected` | the observations JSON the replay must reproduce |
| `--out` | folder for replay.json |
| `--raw` | a saved raw source response for that station |
| `--source` | the source row in the gauge table (default usgs-continuous) |
| `--station` | the station id in the gauge table |
| `--table` | the gauge table: sources, layouts, stations and matching rules (default: the bundled usgs_table.json) |

## `woof hydro verify-usgs score`

| option | what it does |
|---|---|
| `--model` | the model's flows JSON |
| `--observations` | the observed flows JSON |
| `--out` | folder for scores.json and the hydrograph pictures |
| `--reference` | the reference model's flows JSON, scored beside the model |

## `woof hydro verify-usgs stations`

| option | what it does |
|---|---|
| `--attributes` | the station attributes JSON |
| `--feature-field` | JSON pointer, inside a record, to the reach id |
| `--out` | the station/reach table JSON to write (a receipt is written beside it) |
| `--records` | JSON pointer to the records in it, with * for every element |
| `--station-field` | JSON pointer, inside a record, to the station id |

## `woof icechunk`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof icechunk config`

| argument | what it does |
|---|---|
| `store` | an Icechunk store (local path or s3://bucket/prefix) |

| option | what it does |
|---|---|
| `--digest` | print only the digest |
| `--history` | print the replaced documents (restarts under a different config) too |
| `--text` | print only the user's config text (redacted) |

## `woof icechunk-export`

| argument | what it does |
|---|---|
| `PATH [PATH ...]` | a run's export folder (icechunk-export, with export.json), a woof go run folder, or forecast output folders; several folders of one forecast (a run and its resumed continuation) go into one store, the later file winning an overlap |

| option | what it does |
|---|---|
| `--branch NAME` | Icechunk branch (default main) |
| `--delete-after-commit` | unlink each wrfout once the store holds it (default: the export.json's, else keep) |
| `--domains N[,N...]` | export only these grid ids (e.g. 3); the other domains' frames are skipped (default: every domain, or the export.json's) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--finish-file FILE` | with --follow: drain and stop once FILE exists |
| `--follow` | keep exporting frames as they land until --finish-file appears or --parent-pid exits |
| `--group-prefix PREFIX` | put domain N in group PREFIXdNN (default dNN) |
| `--json` | print the final status document on stdout |
| `--name NAME` | the value of {name} in --url (woof go fills it with the config's [experiment] name) |
| `--no-compress` | store arrays with zarr's default codec instead of Blosc zstd+bitshuffle |
| `--parent-created STAMP` | with --parent-pid: that process's creation stamp, so a reused pid is not mistaken for it |
| `--parent-pid PID` | with --follow: drain and stop once PID exits |
| `--poll-seconds S` | with --follow: seconds between looks (default 2) |
| `--state-dir DIR` | where state.json and status.json go (default: the export folder, else PATH/icechunk-export) |
| `--threads N` | arrays encoded at once (default 4) |
| `--url URL` | the store: s3://bucket/prefix, gs://bucket/prefix, file:///path or a directory (default: the export.json's); {name} in it is --name |
| `--zstd-clevel N` | zstd level for the Blosc zstd+bitshuffle compression (default 5) |

## `woof ideal-plan`

| argument | what it does |
|---|---|
| `[namelist]` | stock ideal namelist.input |

| option | what it does |
|---|---|
| `--case {em_heldsuarez}` | WRF build-time test directory, required when no selector or directory identifies it |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--input-directory` | folder holding the case's input files (default: the namelist's folder) |
| `--json` | emit the complete structured inspection receipt |
| `--list` | list source recipes and their missing runtime bindings |

## `woof import-namelist`

| argument | what it does |
|---|---|
| `WPS` | WPS namelist.wps, or one stock polar ideal namelist.input |
| `[INPUT]` | WRF namelist.input (domains/physics/dynamics/bdy_control) |

| option | what it does |
|---|---|
| `--ack ID` | declared-experiment acknowledgement id to write into [experiment].acknowledgements of the resolved TOML (repeatable). WRF namelists cannot spell woof governance declarations, so an import that needs one -- e.g. shortwave-on/longwave-off physics across a window that includes local night -- names the id it wants in its refusal |
| `--domain-sound-steps` | No effect since 3.1, kept for older commands: every import runs each domain on its own time_step_sound, or on WRF's rule for its step and spacing where the namelist gives none. |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--geogrid-tbl PATH` | GEOGRID.TBL (file or directory) whose HGT_M smooth_option/smooth_passes set every domain's terrain smoothing (default: the namelist.wps opt_geogrid_tbl_path, else ./geogrid/ beside it) |
| `--name NAME` | [experiment].name for the resolved TOML (default derived from start time and domain count) |
| `--output PATH` | write experiment TOML (WPS + WRF) or JSON (global ideal) here (omit to print the report only) |
| `--rrtmg-variant {rte-rrtmgp,rrtmg_legacy}` | which scheme runs where the namelist asks for radiation 4 (RRTMG): rrtmg_legacy, the default, is WRF's own RRTMG; rte-rrtmgp is the newer RTE+RRTMGP, whose fluxes differ from WRF's. RTE+RRTMGP's radiation call costs about a third of RRTMG's (0.05 s against 0.16 s on a 251 x 201 x 50 grid) |
| `--source NAME` | the model whose files start and drive the run (hrrr, rrfs, gfs; woof sources lists them): writes the [fetch] table, so woof go runs the file as it is |
| `--static-cache-root DIR` | cache_root of the [static.highres] block a land-cover geog_data_res token (cglc_modis_lcz) imports as (default: the per-user high-resolution cache the engine's default terrain already uses); unused when the namelist names no such token |
| `--terrain-smoothing-precision {float64,wps-float32}` | arithmetic of every domain whose terrain smoother is WPS's default smth-desmth_special x1: wps-float32 reproduces geogrid.exe's HGT_M exactly, float64 is WOOF-ArWen's own smoother (default: the GEOGRID.TBL HGT_M smooth_precision, else float64); every other smoother always runs WPS's float32 |
| `--tiles {on,auto}` | write a [tiles] table with this mode into the TOML, as woof run --met-em --tiles and woof downscale --tiles do: 'on' always streams each domain through host memory a tile at a time, 'auto' streams a domain only when the card cannot hold it. Absent: no [tiles] table |
| `--tiles-vram-gib GIB` | with --tiles: the table's vram_budget_bytes, the card memory the tile planner may use |
| `--urban-fvg` | vegetated ground fraction of the canyon, 0 to 1 (default: the table's); needs --urban-ucm-generation wrf_480 and does not by itself turn on the tree solve |
| `--urban-table-dir` | folder of URBPARM tables to use in place of the bundled ones; their hashes bind the restart identity |
| `--urban-treeoption {0,1}` | WRF 4.8 URBPARM TREEOPTION override (default: the table's); 1 runs the vegetation and tree solve; needs --urban-ucm-generation wrf_480 |
| `--urban-ttscheme {0,1}` | WRF 4.8 URBPARM TTscheme override (default: the table's): 0 diagnoses the tree temperature, 1 carries it as a prognostic; needs --urban-ucm-generation wrf_480 |
| `--urban-ucm-generation {wrf_471,wrf_480}` | single-layer urban numerical generation; omitted imports retain wrf_471 |
| `--wrf-reference {4.8.1,4.8.0,4.7.1}` | the WRF release WOOF-ArWen is pinned against for this import: the release's Registry vocabulary and the scheme generations it runs (the same as --wrf-version with that release; omitted, the newest) |
| `--wrf-version` | the WRF line or release the namelist was written for (3, 4, or a release such as 4.6.1). The line selects the Registry default an omitted &dynamics/use_theta_m takes (3: 0, dry theta, the line operational HRRR v4 runs; 4, the default: 1, moist theta). A V4 release also pins the scheme generations that release runs (4.6.1: WRF 4.6's YSU, sun, Noah-MP snow aging and urban water balance; a bare 4 keeps the newest). The report names the version and what chose it |

## `woof ingest`

| argument | what it does |
|---|---|
| `CONFIG` | experiment TOML ([experiment]/[[domain]] tables, as emitted by `woof domain` or `woof import-namelist`; config-driven runs declare their inputs in [case_data]). A legacy [run]-table RunConfig naming a registered case is also accepted. |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--output NPZ` | initialized-state NPZ output |

## `woof kernels`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof kernels pack`

| argument | what it does |
|---|---|
| `output` | the pack file to write |

| option | what it does |
|---|---|
| `--arch` | SM filter, e.g. sm_120 or sm_89; repeatable |
| `--cache` | override WOOF_KERNEL_CACHE |

## `woof kernels seed`

| argument | what it does |
|---|---|
| `pack` | the kernel pack file to verify and import |

| option | what it does |
|---|---|
| `--cache` | override WOOF_KERNEL_CACHE |
| `--sha256` | expected SHA256; defaults to PACK.sha256 |

## `woof les-batch`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof les-batch compare`

| argument | what it does |
|---|---|
| `a` | the first les-batch output folder |
| `b` | the second les-batch output folder, compared byte for byte with the first, member by member |

| option | what it does |
|---|---|
| `--json` | also write the comparison, member by member, to this JSON file |

## `woof les-batch run`

| argument | what it does |
|---|---|
| `plan` | plan TOML: [les] shape, [member_defaults], [[member]] rows |

| option | what it does |
|---|---|
| `--alone MEMBER_ID` | run only this member, alone, on the default stream (the identity reference) |
| `--device` | card index inside CUDA_VISIBLE_DEVICES |
| `--max-connections` | CUDA hardware work queues for the batch process (CUDA_DEVICE_MAX_CONNECTIONS, 1-32; default 32; 0 leaves CUDA's default of 8) |
| `--members` | comma-separated member ids to run (default: all) |
| `--out` | output folder; one member#### folder per member |
| `--scheduler {threads,lockstep}` | threads: one host thread per member (default); lockstep: one host thread steps every member in turn, each on its own stream |
| `--test-fail-member` | _(accepted, but not listed by --help)_ |
| `--test-fail-step` | _(accepted, but not listed by --help)_ |

## `woof local-da`

| option | what it does |
|---|---|
| `--assimilate-aircraft` | opt-in: assimilate aircraft_level rows of the observation tables (ACARS, PrepBUFR, WIS2) through the pressure-level operator; off, they are counted and refused |
| `--budget-seconds` | advisory wall-time target for preparation, forecast and cycles; does not reduce cycles or impose a runtime deadline |
| `--cadence-seconds` | exact requested whole-second cadence; otherwise derived from scale; never shortened to meet a cost estimate |
| `--capabilities` | print the companion command and field contract without pricing |
| `--card-name` | label recorded beside the timing basis so a review names the card it was priced for |
| `--continuous WINDOWS` | cycle continuously for WINDOWS analysis windows at the reviewed cadence: each window restarts from the previous analysis, assimilates, forecasts and renders, and the boundary forcing is renewed from the same source cycle when a window reaches past it; --status and --stop address the saved plan |
| `--dry-run` | review only; no writes, downloads or device allocation |
| `--epoch` | initial UTC timestamp on a whole-second boundary, including Z or an explicit offset |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--forcing-cadence-hours` | whole-hour source boundary spacing, separate from the whole-second analysis cadence |
| `--forecast-seconds` | length of the forecast that follows the last analysis, in seconds |
| `--free-gib` | free card memory in GiB when less than the whole card is available; defaults to the declared total |
| `--host-gib` | declared host RAM in GiB for advisory comparison with estimated analysis arrays and observation tables |
| `--json` | emit the review as one JSON document on stdout, which this door always does; accepted so a companion can state it |
| `--launch` | launch or resume an existing local-da.json |
| `--obs-table` | existing neutral observation table; repeatable |
| `--out` | new directory to publish experiment.toml, ensemble.toml, experiment.namelist.wps, every other file the published configuration is read with on its own input route, and local-da.json into; refused if it exists |
| `--point` | latitude,longitude |
| `--prepared-config` | configuration authority consumed by the supplied prepared bundle |
| `--prepared-namelist` | WPS authority consumed by the supplied prepared bundle |
| `--prepared-root` | existing portable single-domain prepared bundle, verified by the ordinary forecast reader |
| `--profile` | physics profile name resolved by the authoring authority; defaults to the profile that authority selects at the grid spacing of the selected rung |
| `--radar-grid` | existing radar-grid observation file; repeatable |
| `--region` | west,south,east,north; east<west crosses the dateline |
| `--request-json` | arwen.local-da-request.v1 file, or - for stdin |
| `--run` | launch after publishing the reviewed configuration |
| `--satellite-grid` | existing cloud-water-path grid; repeatable |
| `--scale` | requested rung of the derived ladder; its domain, resolution, members and cycle count are preserved, with lower rungs shown as alternatives |
| `--score PLAN` | score every still-unscored nowcast lead of a saved plan now and exit: each completed window is graded against the MRMS composite nearest 15, 30, 45 and 60 minutes after its analysis, beside the radar-persistence baseline and the difference, and each window receipt is rewritten; a run scores its own leads by default, so this is for the leads whose valid time had not arrived when the run finished |
| `--seed` | base seed for member perturbation and the static covariance samples; the same seed reproduces the same analysis |
| `--source` | background source name resolved by its owner; defaults to the package background source |
| `--source-cycle` | explicit source cycle in UTC; omitted selects one published cycle covering the entire window |
| `--source-input` | ROLE=PATH for original source bytes needed to verify a supplied member identity; repeatable |
| `--source-member` | one source member, separate from the regional ensemble member count |
| `--source-product` | source product selector; source membership never changes the default product implicitly |
| `--source-provider` | provider supported by the selected product owner |
| `--source-root` | local source directory with the existing preparation handoff or native member inventory |
| `--speed-factor` | compute speed relative to the printed reference card, not memory capacity |
| `--status PLAN` | print the continuous status document of a saved plan with its controller liveness, and exit |
| `--stop PLAN` | ask the running continuous controller of a saved plan to stop after its current operation; the request is durable, and a launch made while no controller runs clears it and resumes, so ask again after that launch to stop it |
| `--supplement` | ROLE=PATH consumed by the preparation composition; repeatable |
| `--vram-gib` | declared card memory in GiB; required unless a request document supplies the card |

## `woof mesh`

| option | what it does |
|---|---|
| `--allow-rough-mesh` | WORKAROUND: emit a mesh rougher than the stated smoothness bound. Reported as a workaround in the receipt, never as a setting |
| `--background-km KM` | cell spacing far from every refinement region; with no --refine this is a uniform mesh at that spacing |
| `--card NAME` | size the mesh to this card's measured device footprint; --list-cards prints the ones that have been measured |
| `--cells N` | exact cell count, skipping the device model entirely |
| `--clobber` | replace an existing --out |
| `--density-raster DENSITY.nc` | refine where a woof-hex.density.v1 raster says to: spacing_km on ascending lat/lon, bilinear inside its extent, the finer of it and every other region wins. Its finest value is snapped to the power-of-two ladder like a region spacing, and its slope is limited to this door's smoothness bound (finer, never coarser; the receipt records what moved). Repeatable; works with --spec too |
| `--density-raster-no-limit` | refuse a --density-raster steeper than the smoothness bound instead of slope-limiting it |
| `--dry-run` | size and cost the request, apply both gates, write nothing |
| `--edge-ratio-floor X` | the smallest dvEdge/dcEdge the mesh may have, 0 (off) to 0.3. The generator's default is 0.15: the cells round an edge under it are moved until it opens, and a mesh with no such edge is the same file, byte for byte. Naming a floor makes it a promise: a mesh that still has an edge under it is refused |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--geog DIR` | WPS_GEOG archive the static's terrain, land use, soil, green-ness and albedo come from. Defaults to $GPUWM_WPS_GEOG, then ~/.local/share/woof/WPS_GEOG |
| `--geometry {1,2}` | EXPERIMENTAL: the generator's geometry. 1 (the default) lays halving rings, the ladder every registered mesh was built on. 2 grows the spacing by one rate per cell from each region's line, builds every spacing as asked (no halving ladder) and hands out no mesh with an obtuse triangle; the woof hex doors build with it by default |
| `--list-cards` | print the cards in the sizing table and the largest mesh each measured one holds, then exit |
| `--name TEXT` | label carried into the grid file's provenance attributes |
| `--no-static` | WORKAROUND: write only the grid. The result is NOT runnable -- the mesh registry pins grid AND static, so a lone grid file is refused before any dycore sees it |
| `--nominal-dx-m M` | the nominal spacing the static DECLARES, in metres. Defaults to the grid's own implied value. This scalar is compared FP32-bit-exactly by the mesh registry, so a declaration the grid disagrees with is refused |
| `--out GRID.nc` | grid file to write (not needed with --dry-run or --list-cards) |
| `--ramp-onset WIDTHS` | EXPERIMENTAL, --geometry 2 only: transition widths (0 to 6) over which the ramp's growth rises to its full rate, so the fine zone's line is a bend and not a corner. Default 0 |
| `--receipt JSON` | write the measured receipt here as well as to stdout |
| `--refine LAT,LON,KM,KM` | refine a circle: LAT,LON,RADIUS_KM,SPACING_KM and optionally a fifth TRANSITION_KM. Repeatable -- each row is one region and adding one is data, not a code path |
| `--refine-box LAT0,LAT1,LON0,LON1,KM` | refine a latitude/longitude box: LAT0,LAT1,LON0,LON1,SPACING_KM and optionally a sixth TRANSITION_KM. Repeatable |
| `--regional-halo-rings N` | halo of a --regional-window in background rings from the window. Default: the measured spill (where the spec still asks for more than 2 percent finer than the background) plus max(6, ceil(band_cells)) rings. A halo that does not cover the spill is refused |
| `--regional-window POLY.json` | EXPERIMENTAL: refine and relax only inside this window plus a halo; generators outside stay the frozen level-0 background (still triangulated, so the result is a whole-sphere grid that culls and validates as usual). A GeoJSON Polygon ([lon, lat]) or a Shape row {"kind": "polygon", "vertices_deg": [[lat, lon], ...]}. Needs a graded spec; the receipt's regional_window block measures the halo's centroidal error and gradient |
| `--spec SPEC.json` | read the whole resolution spec from a JSON document instead of building it from --background-km/--refine |
| `--static-out STATIC.nc` | where the matching static goes. Defaults to --out with a .static.nc suffix beside the grid, because the mesh registry admits the two as a pair |
| `--sweeps N` | relaxation budget passed to the generator |
| `--tolerance X` | relaxation convergence tolerance passed to the generator |
| `--triangulation {auto,rebuild,incremental}` | how the Delaunay is kept between relaxation sweeps. incremental keeps the facets and repairs them by Lawson flips; rebuild rebuilds it every sweep (slower). Both write the same bytes. auto (the default) takes rw_mpas_mesh's own default, incremental |
| `--vram-gib X` | device budget in GiB, instead of the named card's total memory (for a card that is shared with something else); needs --card, because the fixed term is per card |

## `woof ml-export`

| argument | what it does |
|---|---|
| `[INPUT ...]` | history files, folders holding them, .gz history files, or ZIPs |

| option | what it does |
|---|---|
| `--append` | add these frames to the export in --out (one frame at a time) |
| `--chunk-yx SHAPE` | horizontal chunk shape: auto (default; 512x512 tiles for planes over 1024x1024 cells, one chunk otherwise), full, or NY,NX |
| `--config TOML` | the run's configuration; its SHA-256 is recorded |
| `--domains LIST` | e.g. d01,d02 |
| `--end TIME` | last valid time kept |
| `--every HOURS` | keep frames on multiples of HOURS from the run's start |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--finalize` | close the export in --out after --append calls |
| `--grid GRID` | native (default), latlon, or latlon:DEG |
| `--icechunk-branch NAME` | Icechunk branch name (default: main) |
| `--icechunk-message TEXT` | Icechunk commit message |
| `--icechunk-repo DIR` | also mirror the exported dNN.zarr datasets into an Icechunk repository |
| `--json` | with --list: the options document; otherwise: progress as JSON lines |
| `--keep-zarr-staging` | with --icechunk-repo: keep the staged dNN.zarr output in --out |
| `--layout {analysis,forecast}` | analysis: time is valid time; forecast: WeatherBench 2's time + prediction_timedelta |
| `--levels SET` | wb13 (default), era5-37, model, model:LIST, or hPa list |
| `--list` | print the level sets, variables and naming schemes |
| `--names SCHEME` | wb2 (default, WeatherBench 2 long names) or era5 (short names) |
| `--out DIR` | the export folder (one dNN.zarr per domain, README.txt, receipt) |
| `--overwrite` | replace an earlier export in --out |
| `--regrid {bilinear,area-mean}` | latlon method (default bilinear) |
| `--skip-unavailable` | write the variables the files can make and record the rest |
| `--start TIME` | first valid time kept |
| `--threads N` | worker threads (default: every core) |
| `--variables LIST` | default, all, +NAME,... or NAME,... (table ids or names) |
| `--zip` | also write <out>-ml.zip (stored entries, opens in place) |

## `woof multi-run`

`--preflight {estimate,alloc,off}` is the only override of the plan's own preflight mode.

| argument | what it does |
|---|---|
| `PLAN.toml` | versioned plan with one or more [[run]] entries |

| option | what it does |
|---|---|
| `--dry-run` | load and bind the plan, print every run's command, derived prepared digests and kernel caches as JSON, and stop: no device is queried and nothing is claimed or launched |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--kernel-cache shared\|per-run\|DIR` | where runs keep compiled GPU kernels: shared (default: the persistent CuPy and CUDA caches an ordinary woof run uses, so only the first run compiles), per-run (each run's own empty <cache>/cupy and <cache>/cuda, for cross-device comparisons and forensics) or a shared directory DIR (overrides the plan's [cache] kernels) |
| `--mem-margin-gib GiB` | card memory kept free beside packed runs' priced peaks (default 1; only with --runs-per-gpu above 1 or auto) |
| `--mps, --no-mps` | start (or reuse) the CUDA MPS control daemon so packed runs' kernels share the card instead of time-slicing; stopped on exit if started here (overrides the plan's [devices] mps) |
| `--mps-active-thread-percentage P` | CUDA_MPS_ACTIVE_THREAD_PERCENTAGE for each run (with --mps) |
| `--mps-dir DIR` | where the MPS pipe and log directories go (with --mps) |
| `--preflight {estimate,alloc,off}` | override the plan's woof check mode: estimate, alloc, or off |
| `--runs-per-gpu N\|auto` | let up to N runs (auto: up to 8) share one GPU, each admitted when its priced forecast peak plus the margin fits the card's measured free memory beside its siblings; runs that do not fit wait for a sibling to finish (overrides the plan's [devices] runs_per_gpu; default 1, one run per GPU) |
| `--summary SUMMARY.json` | summary path relative to the plan (default PLAN.summary.json) |

## `woof obs`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof obs airnow`

| argument | what it does |
|---|---|
| `ARGS ...` | arguments passed to the instrument's binary unchanged, --help included; woof's own flags must come before the instrument name |

Takes no options of its own.

## `woof obs asos`

| argument | what it does |
|---|---|
| `ARGS ...` | arguments passed to the instrument's binary unchanged, --help included; woof's own flags must come before the instrument name |

Takes no options of its own.

## `woof obs dynamical-asos`

| option | what it does |
|---|---|
| `--bbox W,S,E,N` | lon/lat box in degrees; west greater than east crosses the antimeridian |
| `--json` | print a JSON record instead of one line |
| `--list-stations` | list the frozen table's stations inside --bbox and exit; reads no archive and uses no network |
| `--out DIR` | directory to write stations.json and surface.json into. Required unless --list-stations |
| `--refresh` | re-download archive files already in the cache |
| `--stations ID,ID` | fetch these station ids instead of every station the frozen table places inside --bbox |
| `--timeout S` | network timeout in seconds (default 120) |
| `--valid-time ISO8601` | the valid time to match, with its zone (2026-10-05T12:00Z). Required unless --list-stations |

## `woof obs geo`

Takes no options of its own.

## `woof obs geo fetch`

| option | what it does |
|---|---|
| `--bbox` | west,south,east,north in degrees (west > east crosses 180); default the full disc |
| `--cache` | cache directory (default $WOOF_GEO_CACHE or ~/.woof/cache/geo) |
| `--channels` | comma-separated channels of the instrument (C08 or 8; SEVIRI numbers its own 1-11) or band wavelengths (default C08,C09,C10,C14 for ABI and AHI; 6200,7330,11200 for SEVIRI; 6200,7330,10400 for FCI) |
| `--refresh` | re-read even when the cache holds the subset |
| `--root` | store root: s3://us-west-2.opendata.source.coop/bkr/geo (default) or a local mirror ($WOOF_GEO_ROOT) |
| `--satellite` | GOES satellite number (16-19), himawari8 / himawari9, or a Meteosat SEVIRI service: msg (0 degrees, 2025 on), rss (rapid scan), odegree (0 degrees, 2018-2022); or fci (MTG FCI; woof simulates it once `python -m woof.rtm.crtm_build --add-fci` adds its CRTM coefficients) |
| `--summary-json` | write the scene summary and provenance here |
| `--time` | UTC time with offset, e.g. 2025-06-01T18:00Z |
| `--tolerance-minutes` | nearest scan accepted within this many minutes (default 5) |

## `woof obs geo list`

| option | what it does |
|---|---|
| `--channel` | ABI or AHI channel for --satellite (default 8) |
| `--coverage` | open each store and print its readable snapshot and time coverage (slow) |
| `--root` | store root (as for fetch) |
| `--satellite` | only this satellite's segments of --channel (16-19, himawari8, himawari9) |
| `--subdir` | sub-prefix to list (default virtualized; '' = top level) |

## `woof obs glm`

| argument | what it does |
|---|---|
| `ARGS ...` | arguments passed to `rw_goes glm` unchanged |

Takes no options of its own.

## `woof obs goes`

| argument | what it does |
|---|---|
| `ARGS ...` | arguments passed to the instrument's binary unchanged, --help included; woof's own flags must come before the instrument name |

Takes no options of its own.

## `woof obs hail`

| argument | what it does |
|---|---|
| `ARGS ...` | arguments passed to the instrument's binary unchanged, --help included; woof's own flags must come before the instrument name |

Takes no options of its own.

## `woof obs lightning`

| option | what it does |
|---|---|
| `--aggregate` | sum over NxN-cell blocks and spread back (Fierro: a 9 km lightning grid on a 3 km nest is 3) |
| `--end` | window end, UTC, exclusive |
| `--flashes` | flash file or glob (LI-2-LFL .nc, or CSV); repeatable |
| `--grid` | a wrfinput/wrfout/geo_em file giving the mass grid (XLAT, XLONG, DX, DY) |
| `--min-confidence` | drop LI flashes whose flash_filter_confidence is below this |
| `--out` | the file to write the gridded flash rates to |
| `--product {glm,mtg-li-lfl,wrfda}` | the product a CSV flash table comes from (LI-2-LFL files name themselves); its flash rate unit is used unless the reference area and interval are given |
| `--reference-area-km2` | flash rate per this area; default: the product's unit (give both or neither) |
| `--reference-seconds` | flash rate per this time; default: the product's unit |
| `--start` | window start, UTC (e.g. 2026-02-09T12:50Z) |

## `woof obs mrms`

| argument | what it does |
|---|---|
| `ARGS ...` | arguments passed to the instrument's binary unchanged, --help included; woof's own flags must come before the instrument name |

Takes no options of its own.

## `woof obs odim`

| argument | what it does |
|---|---|
| `ARGS ...` | arguments passed to the instrument's binary unchanged, --help included; woof's own flags must come before the instrument name |

Takes no options of its own.

## `woof obs opera`

| argument | what it does |
|---|---|
| `ARGS ...` | arguments passed to the instrument's binary unchanged, --help included; woof's own flags must come before the instrument name |

Takes no options of its own.

## `woof obs radar`

Takes no options of its own.

## `woof obs radar doctor`

Takes no options of its own.

## `woof obs radar fetch`

| option | what it does |
|---|---|
| `--archive ID` | archive id from woof/obs/data/radar_archives_world.json: jma-nict, bom-nci, ideam-s3, kma-apihub |
| `--max-range-km KM` | with --out: trim gates beyond this |
| `--out PACK` | also decode the fetched files into this sweep pack |
| `--out-dir DIR` | where the fetched files go |
| `--quantities Q,Q` | with --out: quantities to carry |
| `--site ID` | the site in that archive's own naming (the table's site_ids says what that is) |
| `--time ISO` | valid time, UTC, e.g. 2019-10-12T09:00Z; the nearest volume within the archive's tolerance is taken |
| `--tolerance-s S` | how far from --time a volume may be (default: the archive's, about half its cadence) |

## `woof obs radar grid`

| option | what it does |
|---|---|
| `--clear-air-from-censor` | build clear-air zeroes from the decoder's own gate codes as well as from finite below-floor gates. Needs a pack carrying censor planes (v2 or v3); a v1 pack is a hard error rather than a silent fallback. Range-folded and ambiguous gates stay excluded either way |
| `--dealias` | unfold radial velocity per sweep before gridding instead of masking every gate that might be folded. Requires scipy |
| `--grid-wrfout WRFOUT` | the wrfout whose georeference the observations are gridded onto; its SHA-256 joins the receipt |
| `--max-elevation-deg DEG` | likewise: the elevation ceiling, stated rather than defaulted |
| `--max-range-km KM` | THE range authority, required rather than defaulted: a build that quietly picked a different range than the one it is compared against produces a plausible, wrong answer |
| `--out NC` | observation file to write |
| `--overwrite` | replace an existing --out |
| `--pack PACK` | the sweep pack, from `pack` or from rw_nexrad |

## `woof obs radar nyquist`

| option | what it does |
|---|---|
| `--file FILE` | one radar file (ODIM geometry is read without payload; other formats are decoded) |
| `--site ID` | the station, for a multi-station file |

## `woof obs radar pack`

| option | what it does |
|---|---|
| `--dir DIR` | directory of single-sweep ODIM files (SCAN) to assemble into one volume, as Germany publishes them. Mutually exclusive with --file |
| `--file FILE` | one whole-volume file: ODIM PVOL, JMA GRIB2 tar, IRIS RAW, Universal Format, CfRadial 1 or DORADE (gzipped or not; the format is read from the file). Repeat it for one station split over files (JMA's N5 reflectivity and N6 velocity tars). Mutually exclusive with --dir |
| `--max-elevation-deg DEG` | drop cuts above this elevation. The 90-degree birdbath a Dutch volume opens with is a calibration cut, not an observation of anything a model column exists for |
| `--max-range-km KM` | trim gates beyond this range |
| `--out PACK` | sweep pack to write |
| `--quantities Q,Q` | ODIM quantity names to carry (DBZH,VRADH). Omitting this carries every quantity in the volume, which is nine of them on a Dutch scan |
| `--site ID` | the station to take from a file that holds several (a JMA tar holds the whole network; `stations` lists them) |
| `--stamp YYYYmmddTHHMMSSZ` | which volume in --dir to assemble, in the spelling `volumes` reports. Required only when the directory holds more than one: taking the newest silently would put a volume nobody asked for behind an ordinary-looking record |

## `woof obs radar sites`

| option | what it does |
|---|---|
| `--bbox W,S,E,N` | select the sites inside this lon/lat box |
| `--no-velocity` | do not require a radial-velocity moment in the assimilability check, for a reflectivity-only assimilation |
| `--require-assimilable` | also run the assimilability check over the selection and report its refusal in full. Without this the verdict field is null rather than true: a check that did not run has no verdict |
| `--site ID` | select one site by its table id |

## `woof obs radar stations`

| option | what it does |
|---|---|
| `--file FILE` | the multi-station radar file (a JMA tar) |

## `woof obs radar volumes`

| option | what it does |
|---|---|
| `--dir DIR` | directory of ODIM .h5 files, not searched recursively |

## `woof obs radar-feeds`

| argument | what it does |
|---|---|
| `ARGS ...` | arguments passed to the instrument's binary unchanged, --help included; woof's own flags must come before the instrument name |

Takes no options of its own.

## `woof obs satweave`

Takes no options of its own.

## `woof obs satweave fetch`

| option | what it does |
|---|---|
| `--bands` | comma-separated wavelengths or names (default 6200,6900,7330,11200) |
| `--bbox` | west,south,east,north in degrees (west > east crosses 180); default the globe |
| `--cache` | cache directory (default $WOOF_SATWEAVE_CACHE or ~/.woof/cache/satweave) |
| `--end` | last time of a span (inclusive); every step from --time |
| `--every-minutes` | span step in minutes (default the store's own: 30 or 60) |
| `--nearest` | round --time to the nearest published step instead of refusing |
| `--no-identify` | do not read 6200/6900 nm to attribute satellites (geometry only) |
| `--refresh` | re-read even when the cache holds the subset |
| `--root` | store root: an https:// or gs:// URL or a directory (default $WOOF_SATWEAVE_ROOT or https://storage.googleapis.com/satweave_1) |
| `--summary-json` | write every scene's summary here |
| `--time` | UTC time with offset, e.g. 2026-11-18T12:00Z (archive: :00/:30; 2026 on: hourly) |

## `woof obs scorecard`

| argument | what it does |
|---|---|
| `manifest` | versioned cases, arms, observation sources and metrics |

| option | what it does |
|---|---|
| `--acquire` | fetch and decode public sources named by acquisition metadata; delete these private inputs after scoring |
| `--data-root` | recorded input root substituted for ${DATA_ROOT} in request paths |
| `--out` | output folder for the JSON receipt, the case and campaign tables and the native sheets |
| `--timeout` | seconds allowed for each existing observation door |

## `woof obs snowda`

Takes no options of its own.

## `woof obs snowda apply`

| argument | what it does |
|---|---|
| `file` | the NetCDF file the next cycle starts from |

| option | what it does |
|---|---|
| `--out` | write the JSON receipt here (default stdout) |
| `--valid` | valid time, ISO 8601 UTC (default: the file's own) |

## `woof obs snowice`

Takes no options of its own.

## `woof obs snowice depth`

| option | what it does |
|---|---|
| `--bbox` | SOUTH,NORTH,WEST,EAST |
| `--fc` | forecast NetCDF, or 'snodas' to cross-verify the SNODAS analysis |
| `--obs {wis2,snotel}` | the observations: SYNOP reports from WIS2, or SNOTEL stations |
| `--out` | write the JSON record here |
| `--quantity {depth,swe}` | snow depth, or snow water equivalent (default: %(default)s) |
| `--scale` | factor taking the forecast variable to metres |
| `--valid` | valid time, ISO 8601 UTC |
| `--var` | variable in the forecast file |
| `--window-h` | SYNOP window width in hours |

## `woof obs snowice ptype`

| option | what it does |
|---|---|
| `--bbox` | SOUTH,NORTH,WEST,EAST |
| `--fc` | forecast NetCDF of class codes, or 'mrms' |
| `--out` | write the JSON record here |
| `--valid` | valid time, ISO 8601 UTC |
| `--var` | variable in the forecast file |
| `--window-h` | SYNOP window width in hours |

## `woof obs snowice seaice`

| option | what it does |
|---|---|
| `--fc` | forecast NetCDF (concentration fraction) or 'persistence' |
| `--hemisphere {nh,sh}` | northern or southern hemisphere (default: %(default)s) |
| `--out` | write the JSON record here |
| `--threshold` | ice concentration from which a cell counts as ice (default: %(default)s) |
| `--valid` | valid time, ISO 8601 UTC |
| `--var` | variable in the forecast file |

## `woof obs stage4`

| argument | what it does |
|---|---|
| `ARGS ...` | arguments passed to the instrument's binary unchanged, --help included; woof's own flags must come before the instrument name |

Takes no options of its own.

## `woof obs streams`

Takes no options of its own.

## `woof obs streams anchors`

Takes no options of its own.

## `woof obs streams fetch`

| option | what it does |
|---|---|
| `--archive` | wis2: a subscriber's archive directory to decode for the window instead of subscribing now |
| `--bbox` | madis-*: keep reports inside S,N,W,E (degrees); default worldwide |
| `--end` | window end, ISO-8601 UTC |
| `--missions` | cdaac-ro: comma-separated missions (default cosmic2,paz,kompsat5) |
| `--networks` | iem-metar: comma-separated IEM networks, or 'all' (default) |
| `--out` | directory; the stream lands under <out>/<stream>/ |
| `--satellites` | goes-dmw: comma-separated, default G18,G19 |
| `--seconds` | wis2: how long to subscribe (default 600) |
| `--start` | window start, ISO-8601 UTC |
| `--stations` | igra2 or ndbc: comma-separated station ids (default all) |
| `--stream {awc-metar,cdaac-ro,gnss-ro,goes-dmw,iem-metar,igra2,madis-acars,madis-mesonet,madis-raob,ndbc,nws-upper-air-text,wis2}` | the observation stream to fetch |

## `woof obs streams hours`

| option | what it does |
|---|---|
| `--cutoff` | information cutoff: an ISO-8601 instant, or 'analysis' for each hour's own instant; rows received later are dropped and counted, rows without a receipt time are kept and counted |
| `--cycle-s` | cycle length in seconds |
| `--end` | last analysis instant, ISO-8601 UTC |
| `--out` | directory for the hourly tables and hours.json |
| `--start` | first analysis instant, ISO-8601 UTC |
| `--tables` | neutral tables (v2 or v1) |
| `--thin-grid` | NLAT,NLON: keep one row per source, variable, cell and ln p layer, the one nearest the analysis instant |

## `woof obs streams streams`

Takes no options of its own.

## `woof obs streams subscribe`

| option | what it does |
|---|---|
| `--out` | directory; the archive lands under <out>/<stream>/archive/ |
| `--seconds` | how long to stay subscribed (default 600) |
| `--stream {wis2}` | the stream to subscribe to; only doors that read a live feed are listed |

## `woof obs streams summary`

| option | what it does |
|---|---|
| `--dir` | the directory `fetch` wrote the streams under |

## `woof obs wis2`

Takes no options of its own.

## `woof obs wis2 e2s`

| option | what it does |
|---|---|
| `--amv-direct SOURCES` | opt-in: add the AMVs WIS2 lacks to satwnd from the producers' open archives, a comma list of goes (GOES-R ABI DMW, read in place from bkr/geo's point stores; goes-nodd reads NOAA's NODD files instead) and himawari (AHI NESDIS NDMW, NOAA NODD); a satellite's product-hour WIS2 already holds is kept from WIS2 (woof.obs.e2s_amv_direct) |
| `--init` | analysis time, ISO 8601 UTC |
| `--out` | directory for <stream>.parquet and wis2-e2s.json |
| `--snapshot` | read this Icechunk snapshot id instead of main's head |
| `--streams` | comma list of prepbufr, gpsro, satwnd, surface, amsua, iasi, cris, amsua_tb, atms_tb, mhs_tb, mws, mwhs2, mwts2, seviri_asr, fci_asr, ami_csr (default: HealDA v2's: prepbufr, gpsro, satwnd, amsua, iasi, cris; amsua_tb, atms_tb, mhs_tb, mws, mwhs2, mwts2, seviri_asr, fci_asr, ami_csr are for fine-tuning and no unmodified model reads them) |
| `--window ('FROM_H', 'TO_H')` | window around --init in hours (default HealDA v2's -45 3) |

## `woof obs wis2 fetch`

| option | what it does |
|---|---|
| `--bbox ('SOUTH', 'NORTH', 'WEST', 'EAST')` | the box to read, in degrees |
| `--end` | window end, ISO 8601 UTC |
| `--families` | comma list of land, ocean, sonde, aircraft, profiler, amv, scat, ro; the satellite families (amv, scat, ro: point winds and GNSS-RO refractivity) are read only when named |
| `--obs-gts` | write OBSPROC obs_gts ASCII here (for 3D-Var / WRFDA) |
| `--receipt` | also write the JSON receipt here |
| `--snapshot` | read this Icechunk snapshot id instead of main's head |
| `--start` | window start, ISO 8601 UTC |
| `--table` | write gpuwm-obs.table.v2 CSV here (for the ensemble filter) |
| `--thin-km` | keep one AMV per box of this size and 50 hPa layer (highest QI) and one scatterometer wind per box; 0 (the default) keeps them all |

## `woof obs wis2 live`

Takes no options of its own.

## `woof obs wis2 live collect`

| option | what it does |
|---|---|
| `--any-cache` | also take other Global Caches' copies (default: only the archive's cache, https://wis2globalcache.s3.amazonaws.com/) |
| `--broker` | broker host, repeatable, in failover order (default: globalbroker.meteo.fr, globalbroker.inmet.gov.br, gb.wis.cma.cn, wis2globalbroker.nws.noaa.gov) |
| `--keep-hours` | drop objects older than this (default 51) |
| `--max-gb` | spool size bound; the oldest objects go first (default 20) |
| `--minutes` | how long to stay subscribed (default: until interrupted) |
| `--spool` | spool directory (objects, index.jsonl, receipt.json) |
| `--topic` | topic filter, repeatable (default: cache/a/wis2/#) |
| `--workers` | download threads (default 8) |

## `woof obs wis2 live e2s`

| option | what it does |
|---|---|
| `--init` | analysis time, ISO 8601 UTC |
| `--out` | directory for <stream>.parquet and wis2-e2s.json |
| `--spool` | a spool `collect` wrote |
| `--streams` | comma list of prepbufr, gpsro, satwnd, surface, amsua, iasi, cris, amsua_tb, atms_tb, mhs_tb, mws, mwhs2, mwts2, seviri_asr, fci_asr, ami_csr (default: HealDA v2's) |
| `--window ('FROM_H', 'TO_H')` | window around --init in hours (default HealDA v2's -45 3) |

## `woof obs wis2 radiances`

| option | what it does |
|---|---|
| `--bbox ('SOUTH', 'NORTH', 'WEST', 'EAST')` | the box to read, in degrees |
| `--end` | window end, ISO 8601 UTC |
| `--instruments` | comma list of amsua, mhs, atms |
| `--out` | directory for <instrument>.npz and receipt.json |
| `--snapshot` | read this Icechunk snapshot id instead of main's head |
| `--start` | window start, ISO 8601 UTC |

## `woof ocean`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof ocean extract`

| argument | what it does |
|---|---|
| `request` | JSON request (docs/ocean/README.md shows one) |

Takes no options of its own.

## `woof ocean prepare`

| argument | what it does |
|---|---|
| `request` | JSON request (docs/ocean/README.md shows one) |

Takes no options of its own.

## `woof ocean prove-forcing`

| argument | what it does |
|---|---|
| `config` | TOML with an [ocean] table: the prepared folder, and the solvers (default waves and surge) |

| option | what it does |
|---|---|
| `--forcing` | JSON that names the folders written by ocean extract, their licence and a source label |
| `--outdir` | output folder; a folder that already holds a run is left alone and a new one is made beside it |
| `--render` | draw the maps too |
| `--research-data-licence` | explicit opt-in to the named non-default data licence |

## `woof ocean render`

| argument | what it does |
|---|---|
| `request` | products-request.json in the output folder of ocean run |

Takes no options of its own.

## `woof ocean run`

| argument | what it does |
|---|---|
| `config` | TOML with an [ocean] table: the prepared folder, and the solvers (default waves and surge) |

| option | what it does |
|---|---|
| `--forcing` | JSON that names the folders written by ocean extract, their licence and a source label |
| `--outdir` | output folder; a folder that already holds a run is left alone and a new one is made beside it |
| `--render` | draw the maps too |
| `--research-data-licence` | explicit opt-in to the named non-default data licence |

## `woof ocean waves`

Takes no options of its own.

## `woof ocean waves audit`

| argument | what it does |
|---|---|
| `request` | the JSON request for this wave data step |

Takes no options of its own.

## `woof ocean waves catalog`

| argument | what it does |
|---|---|
| `request` | the JSON request for this wave data step |

Takes no options of its own.

## `woof ocean waves forcing`

| argument | what it does |
|---|---|
| `request` | the JSON request for this wave data step |

Takes no options of its own.

## `woof ocean waves observations`

| argument | what it does |
|---|---|
| `request` | the JSON request for this wave data step |

Takes no options of its own.

## `woof ocean waves prepare`

| argument | what it does |
|---|---|
| `request` | the JSON request for this wave data step |

Takes no options of its own.

## `woof ocean waves products`

| argument | what it does |
|---|---|
| `request` | the JSON request for this wave data step |

Takes no options of its own.

## `woof ocean waves run`

| argument | what it does |
|---|---|
| `config` | the wave run configuration |

Takes no options of its own.

## `woof ocean waves stage`

| argument | what it does |
|---|---|
| `request` | the JSON request for this wave data step |

Takes no options of its own.

## `woof ocean waves verify`

| argument | what it does |
|---|---|
| `request` | the JSON request for this wave data step |

Takes no options of its own.

## `woof pack-plan`

| argument | what it does |
|---|---|
| `CONFIG [CONFIG ...]` | experiment TOML(s) to run |

| option | what it does |
|---|---|
| `--card, --gpu NAME` | plan for this card from woof estimate's table instead of this box's |
| `--copies N` | N runs of each CONFIG (ensemble members, a hindcast batch) |
| `--deadline-hours H` | every run must finish within H hours of the start (judged at the high end); exits 3 if no option does (1: admission refuses every option, 2: usage or input error) |
| `--emit-plan PLAN` | write the recommended multi-run plan here |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--gpus N` | cards on the runner (default: detected, else 1) |
| `--json` | print the woof.pack-plan.v1 document |
| `--max-slots N` | consider at most N runs per card (default: multi-run's auto cap and the host's cores) |
| `--mem-margin-gib GiB` | card memory kept free beside the priced peaks (multi-run --mem-margin-gib; default 1) |
| `--no-mps` | do not consider CUDA MPS |
| `--objective {makespan,throughput}` | makespan: finish the set soonest (default); throughput: most runs per hour |
| `--prepared` | the runs' inputs are already prepared |
| `--runner TOML` | a [runner] table (woof estimate --runner) |

## `woof physics-catalog`

| option | what it does |
|---|---|
| `--check JSON` | a check request as JSON text, a file, or - for stdin |
| `--emit` | with --check: print the experiment-file physics lines for a mix that runs |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--into EXPERIMENT` | with --check: print this experiment file with the mix's physics in it, after the experiment loader has accepted it |
| `--json` | print JSON for the GUI or scripts |
| `--out NEW.toml` | with --into: write the result here, with the experiment's companion files (its namelist.wps) copied under the new name, instead of printing it |
| `--preset` | print one preset row |
| `--source` | price and default against this data source's default suite |

## `woof prep`

| option | what it does |
|---|---|
| `--accept-licence LICENCE` | explicitly accept a model row's exact restricted/unresolved weight licence; repeat for multiple licences |
| `--ack` | registry-owned expert physics acknowledgement id; repeatable |
| `--as-posted POSTING_DIR` | prepare as an as-posted fetch publishes the window's leads: POSTING_DIR is that fetch's posting/ folder; the preparation starts on the first leads and its seal writes the input manifest, so no --source-manifest pair is given (a mapped source names where with --author-input-manifest, beside the fetched files) |
| `--author-input-manifest` | create an exact mapped or 20CRv3 input manifest; conflicts with an existing --source-manifest/--source-manifest-sha256 pair |
| `--author-mapping` | create-only path for a mapping compiled from --descriptor; the adjacent *.authoring.json receipt binds descriptor/Vtable bytes |
| `--author-only` | author the requested create-only mapped contract or 20CRv3 member manifest and exit; requires --author-input-manifest and does not need run geometry |
| `--bridge` | prebuilt woof all-Rust source-specific GRIB bridge executable; omitted on the era5/gfs routes it resolves through the shared bridge ladder (environment override, a checkout build, staged bridges under ~/.woof/bridges) exactly as woof go does |
| `--canonical-physics-plan-output PATH` | create an exact canonical UTF-8 copy of the plan validated by --validate-physics-plan; refuses an existing output |
| `--child-workers` | bounded CPU worker budget for parallel d02..dNN initialization (1..32) |
| `--composition` | strict gpuwm-mapped-composition-v2 product join contract |
| `--contributing-mapping ROLE=PATH` | cross-source composition: a contributing source's own mapping document under the mapping_role its field_sources binding declares; bytes must hash to the composition's pinned SHA-256 |
| `--cpu-preprocess-bridge` | with --preprocess-backend cpu, the preprocessing library the CPU backend loads (default: the one the resolution ladder picks; WOOF_CPU_PREPROCESS_BRIDGE sets it for every backend) |
| `--cycle` | GFS cycle, YYYY-MM-DDTHH or YYYY-MM-DD_HH:MM:SS |
| `--descriptor` | explicit rw-wps.descriptor.v1 science contract; requires --author-mapping and, for GRIB, --vtable |
| `--domain-source-orography DNN=PATH` | ERA5 hierarchy source-orography binding; repeat once for every domain (d01..dNN). All bindings use --source-orography-variable |
| `--domain-spec` | strict gpuwm-hrrr-target-domain-v1 Lambert root-domain JSON; nested layouts come from --wps-namelist/--namelist-input |
| `--dry-run` | validate route-specific arguments and print the exact internal command |
| `--experiment-config` | the experiment TOML being prepared; its run length stands in for --run-seconds |
| `--experiment-config-suite` | bind the explicitly configured physics suite in the native export |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--extend-root-preparation` | sealed HRRR predecessor to extend by exactly one forcing hour |
| `--forecast-end-hour` | inclusive absolute HRRR source lead |
| `--forecast-start-hour` | absolute cycle-relative HRRR lead used for model time zero |
| `--geog-root` | WPS_GEOG root used to build a domain-specific native static cache; requires --domain-spec and replaces --static-cache/--static-receipt |
| `--gfs-series` | tab-separated HOUR and GFS GRIB2 path inventory |
| `--grib` | combined ERA5 GRIB1 series |
| `--grib2-dump` | override the GRIB2 dump tool; omitted, it resolves through the shared bridge ladder exactly as --grib2-inventory does |
| `--grib2-inventory` | override the GRIB2 inventory tool; omitted, it resolves through the shared bridge ladder (WOOF_GRIB2_INVENTORY, a checkout build, the wheel's bundled copy, then the staged ~/.woof/bridges) |
| `--hierarchy-workers` | bounded mapped d02..dNN initialization workers (1..32) |
| `--history-interval-seconds` | positive output cadence used by HRRR preparation and the prepared-cache forecast identity |
| `--initial-inputs JSON` | separate packaged analysis inventory for the initial state; --source continues to supply every lateral boundary frame |
| `--input` | mapped source file; repeat in deterministic time/file order |
| `--input-list` | file naming the mapped source files, one path per line, in the same deterministic time/file order the repeated --input flag spells; the spelling that keeps a field-per-file source's hundreds of inputs inside the Windows 32 KB command-line limit |
| `--list-sources` | print the provenance-bound source capability manifest as JSON |
| `--mapped-engine {rust,python}` | which engine decodes mapped source bytes; omitted, the default engine runs. `python` is a documented WORKAROUND -- the slower Python decode path, kept reachable so a decode the Rust engine gets wrong has a way around it while the defect is fixed -- not a supported mode to prefer |
| `--mapping` | strict rw-wps.mapping.v1 field/coordinate/target contract |
| `--member-anomaly JSON` | EXPERIMENTAL: a roster member's gpuwm.member-anomaly.v1 declaration, added to the mapped state at the times it names before real initialization |
| `--namelist-input` | the run's WRF namelist.input (required on the HRRR route); nested layouts come from it and --wps-namelist |
| `--namelist-support-report` | classify --wps-namelist/--namelist-input and print the exact stock-WRF versus woof support report as JSON |
| `--no-stock-wrf-export` | prepare the forecast only, and do not attempt the bonus unchanged-WRF wrfinput/wrfbdy export |
| `--output-root` | folder the prepared tree is written to |
| `--physical-base-prepared` | HRRR base preparation whose sealed bridge can be reused |
| `--physical-input-provider` | posted native physical provider with a frozen member plan |
| `--physical-input-store` | sealed native physical snapshots on the target grid |
| `--physical-member-index` | original recipe member index in the posted provider |
| `--physical-output-store` | capture native mapped snapshots before real initialization |
| `--physics-profile` | optional assertion that the experiment IS this shipped single-domain suite, refused on any switch drift; omitted, the config's own physics is prepared as written and its WRF-verification status is reported (the HRRR route still requires a shipped profile: its cold-start evidence contract is profile-keyed) |
| `--pipeline-workers` | HRRR route: decode workers, 1 to 64 (default 8) |
| `--prepare-workers` | HRRR route: independent boundary-slab initializers from f01 on, 1 to 32; f00 uses the same count for its CPU column work (default 2) |
| `--preprocess-backend {cuda,cpu,auto}` | select CUDA or deterministic parallel CPU preprocessing |
| `--preprocess-backend-reason` | _(accepted, but not listed by --help)_ |
| `--preprocess-workers` | threads for CPU preprocessing (default: this machine's CPUs, at most 8, the count its host RAM estimate was measured at; a larger count peaks above that estimate); under --preprocess-backend cuda, the threads of the host steps (masked soil, snow, skin temperature and sea ice), default every CPU |
| `--provenance ROLE=PATH` | composition provenance binding |
| `--root-preparation` | sealed output of the native HRRR root-preparation command; enables parallel d01..dNN hierarchy export for max_dom 1..21; the two namelists remain the topology authority |
| `--run-seconds` | forecast length in seconds the preparation covers (default: the --experiment-config run length) |
| `--sealed-prepared-cache` | opt in to a prefix-sealed operational HRRR root preparation |
| `--show-physics-registry` | print the canonical GPUWM-owned physics registry v2 as JSON |
| `--show-source MODEL` | print one source declaration as JSON |
| `--show-support-matrix` | print the versioned native WRF compatibility matrix as JSON |
| `--source MODEL` | native source adapter id |
| `--source-format {grib1,grib2,netcdf}` | input format; must agree with the sealed rw-wps.mapping.v1 document |
| `--source-manifest, --source-sha256s` | SHA-256 file manifest covering every downloaded source file |
| `--source-manifest-sha256, --source-sha256s-sha256` | expected SHA-256 of --source-sha256s |
| `--source-orography` | the file that holds the source model's terrain height |
| `--source-orography-variable` | the variable of --source-orography that holds it (the ERA5 route's default: SOILHGT) |
| `--source-root` | the folder holding the source's files: the fetched HRRR cycle, the 20CRv3 member files --author-only reads, or, for a source whose fetch-route row declares its folder layout, the folder whose inputs and supplements it binds itself, authoring DIR/inputs.json and preparing into CONFIG-prepared beside the experiment config (CONFIG-prepared-2 and on once that exists) unless --output-root names one |
| `--source-top-pressure-pa` | smallest pressure represented by the selected source; used by --namelist-support-report to reject vertical extrapolation |
| `--static-cache` | sealed static fields to reuse instead of building them from --geog-root; give --static-receipt with it |
| `--static-input` | prepared static input to reuse instead of --geog-root; give --static-receipt with it |
| `--static-receipt` | the receipt of --static-cache or --static-input, given with it |
| `--statics-corridor GRID_IDS` | also seal child-resolution statics over the ground each child can reach (the moving-nest corridor); bare flag covers every child domain, or pass comma-separated child grid ids (e.g. 2,3). Required before the prepared tree runner will honor a [relocation] follow source |
| `--stock-wrf-export {optional,required,off}` | mapped preparation's WRF file product: optional by default, required with early configuration admission, or off |
| `--stock-wrf-namelist-input` | unchanged-stock-WRF namelist matching the native hierarchy except for the certified longwave selection and the stock-only ghg_input and do_radar_ref keys; both declare use_theta_m = 0, the dry theta the exported files hold |
| `--storm-center LAT,LON` | vitals/tracker storm center in degrees |
| `--storm-merge SOURCE` | inner-core donor source; opt-in balanced initialization |
| `--storm-merge-grid SOUTH,WEST,DEGREES,NX,NY` | initialization lattice; background is resampled before insertion |
| `--storm-merge-input FILE` | a donor source file (repeatable; required with --storm-merge): the files the donor source's ordinary fetch writes |
| `--storm-merge-into-member` | the background is one ensemble member and the donor a deterministic core: each member takes the same inner core and keeps its own environment |
| `--storm-merge-perturb-member K/N` | TC-VP1: member K of an N-member ensemble takes its own balanced perturbation of the merged core (intensity, RMW, position) drawn from the packaged table |
| `--storm-merge-perturb-row ROW` | row of woof/data/tc/vortex_perturbation.json (default: default) |
| `--storm-merge-perturb-table TABLE.json` | a vortex perturbation table other than the packaged one |
| `--storm-merge-perturb-vitals VITALS.json` | tc-vitals/1 document (rw_tc_vitals) whose record at the initial time centres the draws |
| `--storm-merge-radius-km` | radius around --storm-center inside which the donor core replaces the background whole (default 150 km) |
| `--storm-merge-supplement ROLE=FILE` | a supplementary donor file under the role its packaged composition names (repeatable) |
| `--storm-merge-width-km` | width of the ring outside that radius over which the donor blends smoothly into the background (default 150 km) |
| `--supplement ROLE=PATH` | composition supplement binding; repeat roles for multiple files |
| `--upper-source-root DIR` | a `woof fetch --source gfs` folder for the same valid times; its isobaric levels carry the column above the source's own top at the initial state and every boundary time (woof.ingest.upper_splice) |
| `--valid-time` | initial UTC time, YYYY-MM-DDTHH or WRF form YYYY-MM-DD_HH:MM:SS. On --source hrrr this is the CYCLE; model time zero is cycle + --forecast-start-hour and is derived for every stage |
| `--validate-hrrr-domain PATH` | validate a strict HRRR target domain and its complete native interpolation window |
| `--validate-physics-plan PATH` | validate and resolve a gpuwm-physics-plan-v2 JSON document |
| `--vortex-init {off,relocate,vitals-da}` | TC initial-state route; the private data-assimilation cycle owns vitals-da |
| `--vortex-inputs` | sealed canonical TC transform declaration for native GFS initialization |
| `--vortex-size-change-limit FRACTION` | largest RMW change of one relocation (default 0.15, the published per-cycle bound) |
| `--vortex-vitals VITALS.json` | tc-vitals/1 document (rw_tc_vitals) holding the record at the initial time |
| `--vtable` | ERA5 GRIB1 Vtable |
| `--wps-namelist` | standard WPS geometry/static-selection namelist |
| `--wrf-version {3,4}` | with --namelist-support-report: the WRF line the namelist was written for, which selects only the Registry default an omitted &dynamics/use_theta_m takes (3: 0, dry theta, the line operational HRRR v4 runs; 4, the default: 1, moist theta) |

## `woof preset`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof preset check`

| argument | what it does |
|---|---|
| `name` | the preset, as woof preset list names it |

Takes no options of its own.

## `woof preset export`

| argument | what it does |
|---|---|
| `name` | the preset, as woof preset list names it |

| option | what it does |
|---|---|
| `--out` | write the namelist to this new file (an existing file is never overwritten); default prints it |
| `--seconds` | run length in seconds written into the namelist |
| `--start` | UTC YYYY-MM-DD_HH:MM:SS |

## `woof preset list`

Takes no options of its own.

## `woof preset prepare`

| argument | what it does |
|---|---|
| `name` | the preset to prepare, as woof preset list names it |

| option | what it does |
|---|---|
| `--cycle` | UTC YYYYMMDDHH |
| `--hours` | forecast hours the inputs cover (default 6) |
| `--mesh` | the mesh name; one with no measured row in the preset is prepared as given |
| `--out` | folder the prepared inputs are written to |

## `woof preset run`

| argument | what it does |
|---|---|
| `name` | the preset to run, as woof preset list names it |

| option | what it does |
|---|---|
| `--card` | the card name recorded in the measurement receipt |
| `--dt` | model step in seconds; required for a mesh with no row in the preset, and overrides the row's step otherwise |
| `--experimental` | run despite unmet requirements; a preset with none launches without it |
| `--fingerprint-every` | full-field hash cadence in steps; defaults to each history endpoint |
| `--grid` | the mesh's grid netCDF; passed to the woof hex forecast door |
| `--history-every-minutes` | history cadence in minutes (default 60); also the full-field hash cadence unless --fingerprint-every is given |
| `--hours` | forecast length in hours; must hold a whole number of model steps |
| `--init` | initial conditions from woof hex init; passed to the woof hex forecast door |
| `--init-source` | provenance sentence for the init, recorded in the receipt (for example "GFS 2026-08-24 00Z") |
| `--invariant` | the native invariant stream the vertical grid is read from; passed to the woof hex forecast door |
| `--lbc-dir` | the folder of lateral-boundary files (lbc.*.nc) for the limited-area grid; passed to the woof hex forecast door |
| `--mesh` | the mesh name; a mesh with a row in the preset takes that row's step and options, any other needs --dt |
| `--out` | the forecast output folder; the measurement receipt and scratch folder are written beside it as OUT.measurement.json and OUT-scratch; passed to the woof hex forecast door |
| `--start-time` | UTC YYYY-MM-DD_HH:MM:SS, checked against the init's own start time |
| `--static` | the static netCDF generated with that grid; passed to the woof hex forecast door |

## `woof preset show`

| argument | what it does |
|---|---|
| `name` | the preset, as woof preset list names it |

Takes no options of its own.

## `woof preset verify-sources`

| argument | what it does |
|---|---|
| `name` | the preset, as woof preset list names it |

Takes no options of its own.

## `woof race`

| argument | what it does |
|---|---|
| `recipe` | recipe ID or registry alias |

| option | what it does |
|---|---|
| `--box-label` | label for the measured box in a dry prediction |
| `--cycle` | HHZ (today UTC) or YYYY-MM-DDTHH |
| `--data-dir` | existing downloaded input cache |
| `--devices` | run the forecast across this many cards |
| `--dry` | predict from observed posting times; no forecast |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--hours` | forecast horizon (default 48; use 1 for the live door test) |
| `--hydro auto\|on\|off\|SETTINGS.toml` | hydro is opt-in: auto keeps the forecast default (off), on enables it, or select settings |
| `--initial-inputs` | separate analysis manifest for the go fallback |
| `--launch-delay` | seconds from analysis LastModified to launch (default 0) |
| `--launch-to-first-step` | seconds from launch to the first completed step |
| `--measurement-note` | measurement workload or prediction assumption, preserved in receipt |
| `--object-endpoint` | S3-compatible listing URL (supports a local HTTP test store) |
| `--outdir` | parent for a fresh receipt/run directory |
| `--poll-seconds` | source listing interval, at least 20 seconds (two sources; default 30) |
| `--posting-times` | timing study JSON; default fetch cycle's live S3 listing |
| `--products` | products defining online, passed to forecast |
| `--publish-lag` | seconds from hour close to products online |
| `--publish-receipt` | explicit hourly publish receipt |
| `--publish-root` | local web root; default RUN/www |
| `--receipt` | JSON with prediction_inputs (or top-level timing keys) |
| `--seconds-per-hour` | measured steady wall seconds per forecast hour, including output workload |
| `--smoke` | turn on HRRR-Smoke (transported smoke, its radiative feedback, RAVE fires); with 2.9.4 a full-CONUS step on 8 RTX 5090 cards took 3.50 s with it against 0.295 s without (not timed since) |
| `--tiles {auto,off,on}` | tiled run: auto (default; off on several cards), off or on |
| `--watch-timeout` | observation budget in seconds; never kills forecast |

## `woof rda`

The WOOF-RDA door, there when WOOF-RDA is installed (`pip install "recast-woof[rda,gpu]"`).  Every word after `rda` goes to WOOF-RDA's own parser, so its commands and their options are listed by `woof rda --help` and `woof rda run --help`.

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof relocation`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof relocation from-track`

| argument | what it does |
|---|---|
| `track` | path file: a CSV with a header row, or a .json list of objects, one per fix; column names come from --time-col/--lat-col/--lon-col/--height-col; (0, 0) fixes are dropped |
| `config` | the domain-tree experiment TOML (projection, [[domain]] geometry and start_time) |

| option | what it does |
|---|---|
| `--cadence SECONDS` | seconds between move opportunities (default 300); a whole number of root steps |
| `--container-margin-cells` | frame cells the sliding parent keeps from the frame's edges (default 10) |
| `--containment-max-move` | cap on one containment slide, frame cells (default: one the slide never meets) |
| `--deadband-cells` | containment dead-band in the parent's cells (default: the widest the parent's slack affords) |
| `--grid-id` | the mover (default: [relocation] grid_id, else the deepest domain) |
| `--height-col NAME` | column holding height, metres (optional; placement is horizontal, so it is reported, not used) |
| `--json` | print the plan as JSON |
| `--lat-col NAME` | column holding latitude, degrees (default 'lat') |
| `--lon-col NAME` | column holding longitude, degrees (default 'lon') |
| `--margin-cells` | mover cells the track keeps from the mover's edges (default 40) |
| `--max-move-parent-cells` | cap on one row (default: the largest planned row, so nothing is clamped) |
| `--min-move-parent-cells` | skip a re-centring move smaller than this while the window still fits (default 1) |
| `--out` | write the [relocation] snippet here instead of printing it |
| `--time-col NAME` | column holding the ISO 8601 time, UTC unless it carries an offset (default 'time') |
| `--write-config TOML` | write the whole config with the placement patched into [[domain]] and [relocation] replaced, validated by reloading it |

## `woof remote`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof remote artifact-index`

| option | what it does |
|---|---|
| `--after-sequence` | last native sequence from the previous timeline page |
| `--domain` | selected committed domain, 1..999 |
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--job` | job ID returned by start or list |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |

## `woof remote list`

| option | what it does |
|---|---|
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--limit` | newest 1..100 jobs |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |

## `woof remote list-products`

| option | what it does |
|---|---|
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |

## `woof remote logs`

| option | what it does |
|---|---|
| `--cursor` | byte cursor from the previous log result |
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--job` | job ID returned by start or list |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--limit` | maximum bytes requested, 1..131072; each response may return less |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |

## `woof remote probe`

| option | what it does |
|---|---|
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |

## `woof remote resume`

| option | what it does |
|---|---|
| `--device` | card index or full GPU UUID on the node; omit to take the node's own default |
| `--dry-run` | review inputs and command; create and launch nothing |
| `--expected-checkpoint-set-sha256` | refuse any checkpoint set member changed since review |
| `--expected-checkpoint-sha256` | refuse a selected checkpoint changed since review |
| `--expected-config-sha256` | refuse inputs changed since the reviewed SHA-256 |
| `--expected-input-sha256` | refuse inputs changed since the reviewed SHA-256 |
| `--expected-prepared-sha256` | refuse a prepared receipt changed since review |
| `--expected-wps-sha256` | refuse inputs changed since the reviewed SHA-256 |
| `--from` | latest valid checkpoint, or its absolute remote path |
| `--geog-root` | existing absolute remote geography directory |
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--job` | job ID returned by start or list |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--outdir` | absolute remote output directory; the run claims its own stamped run folder inside it, so a directory that already collects runs takes another beside them, and a run folder that already exists is refused |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--prepared-root` | existing absolute remote prepared bundle; reuse it without fetch or preparation |
| `--products` | render catalog selectors, all, or none |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--request-id` | name this launch attempt with the 32-character identity a previous reply or timeout printed, so the node answers a retry with the job that attempt already created; omit for a fresh attempt |
| `--section` | line for xsec: products: --section=LAT,LON,LAT,LON or a JSON file on the node; relative paths use the configuration directory (the source job's working directory on resume) |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |
| `--wps-namelist` | with --prepared-root: exact absolute remote WPS authority required by a single-domain bundle |

## `woof remote review-plan`

| option | what it does |
|---|---|
| `--device` | card index or full GPU UUID on the node; omit to take the node's own default |
| `--expected-config-sha256` | the configuration's reviewed SHA-256; a configuration changed since then is refused |
| `--expected-plan-sha256` | the plan's reviewed SHA-256; a plan changed since then is refused |
| `--geog-root` | existing remote geography directory |
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--outdir` | new absolute remote output directory |
| `--plan` | saved local run-plan JSON to stage |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--prepared-root` | existing remote prepared bundle this plan's run option is relocated onto |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--restart` | existing remote checkpoint this plan's run option is relocated onto |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |
| `--wps-namelist` | existing remote WPS authority this plan's run option is relocated onto |

## `woof remote start`

| option | what it does |
|---|---|
| `--config` | existing absolute remote experiment TOML |
| `--device` | card index or full GPU UUID on the node; omit to take the node's own default |
| `--dry-run` | review inputs and command; create and launch nothing |
| `--expected-config-sha256` | refuse inputs changed since the reviewed SHA-256 |
| `--expected-input-sha256` | refuse inputs changed since the reviewed SHA-256 |
| `--expected-prepared-sha256` | refuse a prepared receipt changed since review |
| `--expected-wps-sha256` | refuse inputs changed since the reviewed SHA-256 |
| `--geog-root` | existing absolute remote geography directory |
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--outdir` | absolute remote output directory; the run claims its own stamped run folder inside it, so a directory that already collects runs takes another beside them, and a run folder that already exists is refused |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--prepared-root` | existing absolute remote prepared bundle; reuse it without fetch or preparation |
| `--products` | render catalog selectors, all, or none |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--request-id` | name this launch attempt with the 32-character identity a previous reply or timeout printed, so the node answers a retry with the job that attempt already created; omit for a fresh attempt |
| `--section` | line for xsec: products: --section=LAT,LON,LAT,LON or a JSON file on the node; relative paths use the configuration directory (the source job's working directory on resume) |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |
| `--wps-namelist` | with --prepared-root: exact absolute remote WPS authority required by a single-domain bundle |

## `woof remote start-plan`

| option | what it does |
|---|---|
| `--bundle-id` | the staged plan bundle's id, as review-plan printed it |
| `--expected-bundle-sha256` | the bundle SHA-256 that review-plan printed; a bundle changed since review is refused |
| `--expected-config-sha256` | the config SHA-256 that review-plan printed; a config changed since review is refused |
| `--expected-input-sha256` | the input SHA-256 that review-plan printed; a input changed since review is refused |
| `--expected-plan-sha256` | the plan SHA-256 that review-plan printed; a plan changed since review is refused |
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--request-id` | name this launch attempt with the 32-character identity a previous reply or timeout printed, so the node answers a retry with the job that attempt already created; omit for a fresh attempt |
| `--source-inputs-file` | completed local review whose selected raw inputs must still match |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |

## `woof remote status`

| option | what it does |
|---|---|
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--job` | job ID returned by start or list |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |

## `woof remote stop`

| option | what it does |
|---|---|
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--job` | job ID returned by start or list |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |

## `woof remote sync-artifacts`

| option | what it does |
|---|---|
| `--cache-root` | owned local cache for this job's raw frame objects |
| `--domain` | selected committed domain, 1..999 |
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--job` | job ID returned by start or list |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--reader-leases` | the visual reader retains shared OS leases for every frame clone |
| `--sequence` | exact native output commit sequence; omit for latest |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |

## `woof remote sync-native-plots`

| option | what it does |
|---|---|
| `--cache-root` | local folder for selected native PNG galleries |
| `--domain` | selected committed domain, 1..999 |
| `--height` | panel height in pixels, 256..4096; with neither size each canvas follows its domain (a width alone takes 900) |
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--job` | job ID returned by start or list |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--layout {auto,fixed}` | auto (the default when no size is given) sizes each canvas from its domain; fixed keeps the requested size, 1200x900 when none is given |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--products` | render catalog selectors separated by commas; omit for this run's own selection, empty for the node's default set |
| `--profile {viewer-2d-v1,full-science-v1}` | native processing profile the gallery draws from; omit for the compact viewer profile |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--sequence` | exact native output commit sequence |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--theme` | built-in theme or theme JSON path on the node; files may extend woof-light or woof-dark |
| `--width` | panel width in pixels, 256..4096; with neither size each canvas follows its domain (a height alone takes 1200) |
| `--workspace` | existing absolute remote workspace directory |

## `woof remote sync-outputs`

| option | what it does |
|---|---|
| `--after-sequence` | last native sequence from the previous timeline page |
| `--cache-root` | owned local directory for this run's committed output set |
| `--domain` | selected committed domain, 1..999 |
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--job` | job ID returned by start or list |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |

## `woof remote sync-processed-frame`

| option | what it does |
|---|---|
| `--cache-root` | owned local directory for immutable native processed stores |
| `--domain` | selected committed domain, 1..999 |
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--job` | job ID returned by start or list |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--sequence` | exact native output commit sequence; omit for latest |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |

## `woof remote sync-processed-frame-v2`

| option | what it does |
|---|---|
| `--cache-bytes` | local viewer cache budget in bytes; default 2 GiB |
| `--cache-root` | owned bounded local cache for compact native fields |
| `--domain` | selected committed domain, 1..999 |
| `--expected-run-id` | require this exact native producer run identity |
| `--host` | existing SSH alias or user@host |
| `--identity` | existing local SSH identity path; contents are never copied |
| `--job` | job ID returned by start or list |
| `--json` | one versioned JSON result line; exit 0 or 2 |
| `--port` | SSH port (otherwise SSH configuration applies) |
| `--prefetch-sequences` | up to eight committed loop sequences separated by commas |
| `--products` | render catalog selectors separated by commas; an empty value takes the node's own default set |
| `--profile {viewer-2d-v1,full-science-v1}` | the native processing profile: viewer-2d-v1 (default, compact) or full-science-v1 |
| `--python` | absolute remote Python path with WOOF-ArWen installed |
| `--reader-leases` | viewer retains shared native-store object leases |
| `--sequence` | exact committed sequence; omit for latest |
| `--ssh-config` | existing local OpenSSH configuration path |
| `--workspace` | existing absolute remote workspace directory |

## `woof render`

`--pair-labels`, `--pair-subtitle` and `--pair-title` title and label the paired CPU-vs-GPU figure `--pair` composes.

| argument | what it does |
|---|---|
| `[WRFOUT ...]` | wrfout NetCDF files, a wrfout directory, or the output folder printed by woof go |

| option | what it does |
|---|---|
| `--annotate FILE.json` | rust engine: override the panel title and the three subtitle slots (title, title_suffix, subtitle_left, subtitle_center, subtitle_right). A short badge belongs in the centre slot; anything sentence-length belongs on the left, which owns the row's width |
| `--barbs` | rust engine: draw the wind as BARBS, overruling both the automatic choice and any inherited RUSTWX_WIND_STREAMLINES |
| `--bounds W,E,S,N` | zoom: draw the map over this geographic extent in degrees, e.g. --bounds=-94.6,-92.8,45.45,46.55; the engine lays out the title and colour bar for the zoomed frame (wrfout, --diff and --cf renders). On a canvas sized from the domain, a box that is the whole domain written in degrees draws the domain's own frame |
| `--cf FILE.nc` | render a native CF diagnostic grid with file source provenance |
| `--cf-table FILE.json` | CF variable product table (default: packaged production rows) |
| `--compare REFERENCE[,REFERENCE...]` | draw each frame beside ordered native references (for example hrrr,mrms or hrrr,rrfs,mrms), on one grid and colour scale. Forecast references share the valid time; observation panels label their actual observation time. The native --list-products catalogue lists references and supported products. WRFOUT may be frames or a run folder. The map rasters are filled on a CUDA card: the first one CUDA_VISIBLE_DEVICES exposes (CUDA's device 0 when it is unset; the run names the card it uses). RUSTWX_RASTER_DEVICE=cpu fills them on the CPU |
| `--compare-cache DIR` | where fetched reference subsets are kept between renders (default ~/.woof/cache/compare-reference) |
| `--compare-cycle YYYYMMDDHH` | compare against THIS reference cycle instead of the run's own start time |
| `--compare-difference {auto,on,off}` | run-minus-reference panels: 'auto' (default) draws continuous differences with one reference and only field panels with a reference list; 'on' adds a difference for each reference whose units have a difference ladder; 'off' never |
| `--compare-gallery DIR` | also copy every sheet, flat, into DIR; DIR may equal the output directory. Multi-reference sheets keep the requested panel order |
| `--compare-label TEXT` | the title over the run's panel (default WOOF) |
| `--compare-offline` | never fetch: use only --compare-reference-dir and the cache |
| `--compare-reference-dir DIR` | read the reference's GRIB2 files from DIR (by their published names, flat or under the bucket's own folders) before fetching anything |
| `--context-wrfout FILE` | _(accepted, but not listed by --help)_ |
| `--contour-file FILE.nc` | CF contour companion on the fill grid (default: --cf file) |
| `--contours NAME[,NAME]` | CF probability contours at each table row's contour_level |
| `--curved-quivers` | rust engine: draw the wind as speed-scaled arrows that bend along the flow through each barb point (a streamline segment as long as the straight arrow), head downstream, with a key |
| `--diff ('A_RUN', 'B_RUN')` | draw each product as run A minus run B: two folders of wrfout frames (or two files), paired by valid time; refused by name when the runs do not share a grid (rust engine; no wrfout arguments) |
| `--diff-labels ('A_NAME', 'B_NAME')` | the two runs' names on the difference panels (default: the two folder names) |
| `--diff-sheet` | also draw an A \| B \| A minus B sheet per product |
| `--diff-table {table,auto,FILE}` | the difference colour bars: table (default: the fixed per-product bars, so the frames of a loop share one), auto (every bar fitted to its own difference) or a JSON file whose keys replace the built-in table's (schema in tools/rustwx/crates/rustwx-render/data/difference.json; RUSTWX_DIFFERENCE_TABLE is the environment spelling). Under every choice a fixed bar that would draw a nonzero difference as blank is fitted to it, and every panel prints the largest \|A-B\| and how many cells differ |
| `--dpi N` | PNG resolution, matplotlib engine (default 150) |
| `--engine {auto,rust,matplotlib}` | render engine: the vendored Rusty Weather renderer (campaign plot quality; 151 implicit-render catalog candidates per file) or the matplotlib workaround; 'auto' (default) uses rust whenever its binary is built and probes as runnable, and REFUSES otherwise rather than drawing weather fields with matplotlib -- 'matplotlib' asks for that workaround by name and announces itself |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--grib2-out DIR` | also export every input frame as native surface and pressure-level GRIB2 |
| `--heavy` | rust engine: also compute the heavy ECAPE product family at import (SBECAPE/SBNCAPE/SBECIN, ECAPE SCP/EHI/...; adds substantial per-frame import time) |
| `--hubwind-config JSON\|TOML` | hub heights, turbine, exceedance and ramp settings; JSON options or [hubwind] TOML |
| `--inputs-from FILE` | _(accepted, but not listed by --help)_ |
| `--isotherms L,L,...[@H]` | rust engine: the isotherms (C) drawn on every section, with an optional highlighted one after '@' (e.g. 0,-5,-10,-15,-20@-10); default 0,-10,-20,-30,-40 |
| `--ladder PRODUCT=NAME\|FILE` | rust engine: draw PRODUCT with a colour ladder: a built-in (nws-reflectivity, gray-reflectivity, velocity) or a text file of 'value #rrggbb' rows ending with the top value alone (docs/public/RENDER-OVERLAYS.md). With --range for the same product, the ladder is spread over the range. Repeat for more products |
| `--layout {nested,flat}` | how the PNGs are arranged inside this render's run folder: 'nested' (default) files each picture at <run folder>/<domain>/<product>/<valid-day>/<file>.png (domain as d02-3km / d05-111m / native_grid, valid-day as YYYY-MM-DD), so a run's thousands of frames are separated by nest, by chart and by day and a script can predict a path without globbing; 'flat' writes every picture directly into the run folder, which is what releases up to 2.4.1 did and is kept only for consumers still written against it (with --run-stamp off it is the v2.4.1 tree exactly) |
| `--list-products` | list the engine's product catalog with per-file availability (why each product is or is not renderable from this wrfout) instead of rendering |
| `--observation FILE` | CF observation grid or MRMS GRIB2/gz beside the diagnostic on one ladder and extent |
| `--observation-variable NAME` | variable in a CF observation file (default: --variable) |
| `--out DIR` | where the PNGs go (default out/render). Each render claims its own timestamped run folder under it, so two renders never overwrite each other; point it at an existing run-... folder to draw into that one |
| `--overlays FILE.json` | rust engine: draw map overlays given in geographic DEGREES on every panel -- lines, closed boxes, markers, labels and range rings. This is the seam a boundary-zone frame, tile seams, storm-report markers and radar sites needed; marker shapes (circle, plus, cross, triangle, triangle_down, square, diamond, star), label size and CSV tables of points (cities, storm reports) are described with an example in docs/public/RENDER-OVERLAYS.md. Omitted, the renderer runs no overlay code and the PNGs are byte-identical |
| `--pair ('A_DIR', 'B_DIR')` | compose two runs' rendered PNG directories into labeled side-by-side comparison sheets (no wrfout arguments) |
| `--pair-labels ('LEFT', 'RIGHT')` | panel labels (default: the two directory names) |
| `--pair-subtitle TEXT` | optional pair-sheet subtitle |
| `--pair-title TITLE` | pair-sheet title (default 'Paired comparison') |
| `--products LIST` | comma-separated products, or a set: 'standard' (default), about thirty maps a forecaster opens first, leaving out the ones with nothing on them; 'standard,NAME' adds to it; 'all', every map these files can draw. Short names: refl, t2, wind10, precip, olr; with the rust engine these are refl=composite_reflectivity, t2=2m_temperature, wind10=10m_wind_speed_and_direction, precip=total_qpf, olr=var:wrf_olr, raw catalog slugs (sbcape, srh_0_1km, ...) also work and 'all' renders its full catalog; 'experimental' (EXPERIMENTAL, opt-in: 'all,experimental') adds 3.0.15's new winter maps (snow, sleet, freezing rain and rain since the start, 24 h snowfalls, NBM-ratio snowfall), which 'all' leaves out; each is also drawn when named |
| `--quiver-reference KT` | rust engine, with --quivers or --curved-quivers: the key arrow's speed in knots (absent, the level's own: 20 kt at the surface, 30 at 850 mb, 100 at 250 mb) |
| `--quivers` | rust engine: draw the wind as speed-scaled ARROWS at the barb points instead of barbs, each as long as its speed against a key arrow in the map's lower-right corner |
| `--radar-colors {standard,classic}` | rust engine: the colour tables the reflectivity and radial velocity products draw with -- standard (the radar tables, the default) or classic (the reflectivity ladder and blue-red velocity scale before 2.8.5). One name selects every radar-table product; RUSTWX_RADAR_COLORS is the environment spelling, which `woof go` and `woof run` renders also read |
| `--radar-volumes FILES\|FOLDER` | rust engine: NEXRAD level II volume files or folders (repeat, or separate with ';') for the observed-radar products var:obs_radar_lowest_tilt and var:obs_radar_composite, drawn on the model's own map frame; per radar, the volume nearest each frame's valid time (within 10 minutes) is used (docs/public/RENDER-LEVELS-AND-RADAR.md) |
| `--range PRODUCT=LOW:HIGH[:STEP]` | rust engine: draw PRODUCT on a fixed value range, for example 1km_reflectivity=5:75 (each value keeps its colour; with a STEP, a band edge every STEP). Repeat for more products. Omitted, every bar is the product's own |
| `--receipt FILE.json` | CF input, output and per-stage timing receipt |
| `--run-stamp {on,off}` | put this run's PNGs in its own timestamped folder under --out (default on): --out/run-<YYYYMMDD>-<HHMMSS>Z_i<YYYYMMDD><HHMM>Z/ (launch instant UTC, then the model initialisation time; the _i part is omitted when the run's init time cannot be read). Successive runs of one configuration then never overwrite or interleave each other. 'off' writes straight into --out, which is what releases up to 2.4.1 did; it is kept only for a consumer still written against that and is a workaround, not a supported alternative |
| `--scale PRODUCT=MIN:MAX[:STEP]\|PRODUCT=standard` | draw PRODUCT on a fixed colour scale, in the units its colour bar shows: PRODUCT=MIN:MAX (about 20 bands), PRODUCT=MIN:MAX:STEP, or PRODUCT=standard for its standard scale with nothing fitted (all=standard: every product). Repeat for more products, e.g. --scale 2m_temperature=25:55:1. Without it a map whose scale follows its field is held, for the whole run, on the scale its first frame set (<run folder>/colour-scales) |
| `--scale-hold DIR` | where the run holds each map's colour scale from its first frame (default <run folder>/colour-scales). The doors that draw a forecast's frames as they land, each in a scratch folder, name the run's own so every frame shares it |
| `--section lat,lon,lat,lon\|FILE.json` | rust engine: the line the vertical-section products (xsec:<fill>[/<overlay>...] in --products, any 3-D wrfout field on a height axis) are cut along; a JSON file gives {start, end} or a {points, extend_km} polyline |
| `--section-across KM` | rust engine: also draw each section product across the line, this many km long, through the fill's maximum column |
| `--section-size WxH` | the size a cross-section is drawn at; absent, a section is landscape 2:1 at the map's width, because a vertical cut handed the map's own size comes out portrait |
| `--section-top-km N` | rust engine: the ceiling of a section's height axis, 1-40 km; absent, the engine fits up to 14 km, which draws a shallow feature in the bottom fourteenth of the frame -- give it 3 for a boundary-layer cut |
| `--series` | rust engine: render compatible files from each run/domain/episode as one timeline, including multi-hour products |
| `--size WxH\|auto` | output pixels, rust engine; 'auto' (the default) sizes each canvas from its domain's shape, WxH draws a canvas W wide and H tall, taller only by the rows a header needs to be drawn whole; a product of several panels fills exactly W x H, or is left out by name with the smallest size that holds it |
| `--source-label TEXT` | model/provenance label stamped on every plot (default: the model a file names in its GPUWM_MODEL_LABEL attribute, else 'WOOF-ArWen <the executing version>'); set it when rendering wrfout files this model did not produce, so the sheet does not claim them |
| `--streamlines` | rust engine: draw the wind as STREAMLINES instead of barbs on every product that carries a wind layer. Without either flag the engine keeps its automatic choice (streamlines on curvilinear and projected grids, barbs on plain lat/lon), and the RUSTWX_WIND_STREAMLINES environment variable still works; this flag and --barbs outrank it |
| `--strip {auto,row,column}` | EXPERIMENTAL, with --compare: draw one strip per product and time instead of a sheet of finished panels: the observations, the forecast references, then the run, each map at one size on the run's grid, one shared colour scale and bar, and no text on a map. 'auto' (the default) sets them side by side, or stacked when the domain is so wide that a row would be a thin band; 'row' and 'column' force one. A reference with no such product is left out of that product's strip and named. A .json record beside each picture holds every map's place and projection. The canvas follows the domain, so --size does not apply |
| `--theme NAME\|FILE.json` | rust engine: the render theme -- a built-in name (default, dark) or a JSON theme file naming the surface, the inks, the basemap linework, the colorbar chrome, the fonts and the colormap overrides (schema in tools/rustwx/crates/rustwx-render/src/theme.rs; RUSTWX_THEME is the environment spelling). Omitted, the engine draws its own look and the PNGs are byte-identical |
| `--timeidx N\|all` | frame index within each file (within each timeline with --series), or 'all' (default) |
| `--units {auto,us,metric}` | the units of every map: us (F, inches), metric (C, mm, cm of snow), or auto (default): US units for a run in the United States and metric units everywhere else. Wind stays in knots |
| `--valid UTC` | CF valid time in ISO UTC (default: first record) |
| `--variable NAME` | CF field selected by variable name; product and units come from the CF table |

## `woof report`

| argument | what it does |
|---|---|
| `[RUNDIR]` | the run directory to collect from (default: the current directory, so `woof report` with no arguments inside a run works; when the current directory holds no receipt but out/run below it does, that one is read and the manifest says so) |

| option | what it does |
|---|---|
| `--dry-run, --list` | print the manifest -- everything that would be included, redacted and reported missing -- and write nothing |
| `--exit-code N` | the exit status the failing command returned, recorded in the manifest (nothing on disk records it) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--log FILE` | an additional log file to include, for output that was redirected outside the run directory (repeatable) |
| `--output, -o PATH` | where to write the zip: a file path, or a directory to name it in (default: the current directory, falling back to the system temporary directory and then your home directory if a write is refused) |

## `woof research`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof research attributes`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--json` | emit supported attributes, units, extrema, reductions and model-level semantics as compact JSON |

## `woof research catalog`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--json` | emit the complete native catalog and hardware profiles as compact JSON |

## `woof research create`

| argument | what it does |
|---|---|
| `configuration_id` | exact configuration id from research catalog; existing-state recipes must continue from their supplied archive or scenario |

| option | what it does |
|---|---|
| `--ack` | native source acknowledgement code; repeat for each required acknowledgement |
| `--cycle` | input cycle in UTC, YYYY-MM-DDTHH; latest uses native source discovery |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--hardware-class {auto,8,12,16,24,32}` | resource profile; does not declare available memory |
| `--hours` | explicit whole-hour study duration; omitted keeps the recipe's duration |
| `--json` | emit the created workspace receipt, geometry, resource budget and required next steps as compact JSON |
| `--name` | descriptive name for this study; omitted keeps the recipe title |
| `--nz` | explicit vertical-level override |
| `--out` | new experiment TOML path; existing configuration or companion files are never replaced |
| `--physics-profile` | native physics suite override; omitted keeps the admitted source default |
| `--point LAT,LON` | centre latitude and longitude; native sizing fits coverage to the actual budget and enforces the recipe's minimum span |
| `--polygon GEOJSON` | GeoJSON study footprint; retain its full required coverage |
| `--source` | native input source id (default gfs); source, cycle and research method must be compatible |
| `--tiles {off,auto,on}` | explicit native tile-streaming mode; host-memory and transfer costs remain subject to admission |
| `--vram-gib` | explicit capacity estimate; omit to measure actual total/free memory |

## `woof research hardware`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--hardware-class {auto,8,12,16,24,32}` | resource profile; does not declare available memory |
| `--json` | emit capacity, free-memory budget and selected resource profile as compact JSON |
| `--vram-gib` | explicit capacity estimate; omit to measure actual total/free memory |

## `woof resume`

| argument | what it does |
|---|---|
| `CONFIG` | the run's folder, or the SAME config the interrupted run used; the restart identity check refuses any other. An argument that is not a readable file is tried with the .toml extension a file manager hides, then against --outdir, and last against the configuration the run in --outdir recorded for itself (child.toml, experiment.toml or captured-config-<run id>.toml) |

| option | what it does |
|---|---|
| `--allow-shared-gpu` | UNSUPPORTED: permit another substantial CUDA compute context; device verification and the GPUWM UUID lock remain enforced |
| `--arwen-plus` | EXPERIMENTAL: WOOF-ArWen+, the fused fast paths, on every domain whose configuration they hold; a run they hold no part of is refused by name before anything is fetched (docs/arwen-plus.md). The same as ARWEN_PLUS=1 |
| `--directory-input-hash {inventory,content}` | how declared directory inputs (the static geography tree) are bound to this run's identity: 'inventory' (default) uses relative path, size, and mtime; 'content' reads every file and uses its SHA-256. Use 'content' when two runs being compared for byte identity stage their geography separately, and when an mtime-preserving change to that tree must not go unnoticed (docs/public/DETERMINISM.md). Also settable as WOOF_DIRECTORY_INPUT_HASH. |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--from CKPT\|latest` | explicit gpuwmrst_*.npz checkpoint, or 'latest' (default) to take the newest set in --outdir whose members validate |
| `--gpu-uuid GPU-UUID` | physical GPU UUID to lock for a one-card run. With [devices] count > 1 use ids in CUDA_VISIBLE_DEVICES order |
| `--health-debug` | enable debug phase health attribution hooks |
| `--hours N` | run the forecast to hour N, past the end it was configured with: only the added hours are fetched and computed |
| `--icechunk-delete-after-commit` | delete each history frame once the store has committed it, so the disk holds only the export's backlog; the model waits for space when the disk runs low (same as [output] icechunk_delete_after_commit) |
| `--icechunk-store URL` | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |
| `--keep-checkpoints N` | how many complete checkpoint sets the run keeps in its folder (default 1, enough to resume); 0 keeps every set, which a later branch or downscale from an earlier hour needs. Without it WOOF_KEEP_CHECKPOINTS decides when it is set |
| `--keep-member-files` | also keep every member's full history files; without it an ensemble keeps each member's surface fields and any-point column store |
| `--members N` | make an N-member ensemble with aggregate products |
| `--no-memory-gate` | run a case whose priced peak envelope exceeds this card's free memory anyway, as `woof go --no-memory-gate` does: the envelope is an upper bound and the card's own allocation then decides; a model state too big to build at all is still refused |
| `--no-supervise` | run the experiment in this process (escape hatch; disables fresh-process recovery and exclusive-GPU supervision) |
| `--outdir OUT` | the interrupted run's folder: the wrfout/checkpoint directory (default out/run), or for a forecast woof go started its run-... folder or the case folder that holds it (looked for in <config-stem>-go beside CONFIG when not given) |
| `--output-config TOML` | Read [output] formats and icechunk_store from TOML; CLI values override it |
| `--output-format FORMATS` | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |
| `--prep-timeout SECONDS` | optional preparation heartbeat timeout; default is no timeout until integration begins |
| `--restart-roster JSON` | continue the exact original members from a durable ensemble restart roster |
| `--supervisor-max-restarts N` | fresh-process recovery attempts (default 3) |

## `woof run`

`--allow-shared-gpu`, `--gpu-uuid`, `--prep-timeout` and `--supervisor-max-restarts` are the command-line spellings of settings STREAMING.md documents only as run-plan keys. To split a configuration-driven forecast across cards, set `[devices] count = 2` in the TOML. See [MULTIGPU.md](MULTIGPU.md) for card selection.

| argument | what it does |
|---|---|
| `[CONFIG]` | experiment TOML ([experiment]/[[domain]] tables, as emitted by `woof domain` or `woof import-namelist`; config-driven runs declare their inputs in [case_data]). A legacy [run]-table RunConfig naming a registered case is also accepted. |

| option | what it does |
|---|---|
| `--allow-shared-gpu` | UNSUPPORTED: permit another substantial CUDA compute context; device verification and the GPUWM UUID lock remain enforced |
| `--analysis BUNDLE` | WRF inputs: start from an analysis bundle (wrf-analysis-bundle/1, docs/analysis-bundle-wrf.md): a directory or its manifest.json. Every file is checked by SHA-256, and a grid, vertical coordinate or static field other than the run's is refused by name. The analysis (or, with --iau on, its background) becomes the run's wrfinput; with --restart or --restart-from it is added at the restart instant |
| `--analysis-work DIR` | with --analysis: where the door writes what it derives (the run directory, the background, the rebased boundary, the plan); default <outdir>.analysis-work/<manifest digest> |
| `--arwen-plus` | EXPERIMENTAL: WOOF-ArWen+, the fused fast paths, on every domain whose configuration they hold; a run they hold no part of is refused by name before anything is fetched (docs/arwen-plus.md). The same as ARWEN_PLUS=1 |
| `--benchmark` | WRF inputs: time the forecast as a benchmark. Draws no products and runs no post-run verification, then prints the read, init, first step, steps and write times WRF's rsl.out reports, and the process total (also OUTDIR/benchmark-timing.json) |
| `--card` | target card for tiled execution, e.g. 16gb |
| `--checkpoint-at TIMES` | WRF inputs: write only these scheduled checkpoints, as comma-separated WRF valid times (2022-06-13_22:00:00) or `end`; each must be a restart_interval instant of the run. Absent writes every scheduled checkpoint |
| `--child-strip I,J,NX,NY,RATIO[,WIDTH]` | save a perimeter strip for an offline child. --met-em writes for active direct nests by default. Use off to disable. Use one-based parent starts and child mass-cell counts, 'namelist' for direct children of d01, or a separate namelist.input path. Repeat for siblings. |
| `--directory-input-hash {inventory,content}` | how declared directory inputs (the static geography tree) are bound to this run's identity: 'inventory' (default) uses relative path, size, and mtime; 'content' reads every file and uses its SHA-256. Use 'content' when two runs being compared for byte identity stage their geography separately, and when an mtime-preserving change to that tree must not go unnoticed (docs/public/DETERMINISM.md). Also settable as WOOF_DIRECTORY_INPUT_HASH. |
| `--edge-advect-minutes MIN` | Experimental for WRF inputs, off by default. Advect vapor, potential temperature and winds along edges. MIN must divide each interval. In a 3 km test, 15 min shortened a 209 km rain band to 166 km. |
| `--edge-hold KM` | Hydrometeor envelope in km (0 keeps the linear table). With WRF inputs, opt into linear GPUWM wrfbdy hydrometeor tables. Prepare them with lbc_hydrometeor_envelope_km = 0. Experimental Morrison handover derives missing number tables in correct mode. Without the flag WRF inputs retain flow-dependent condensate. |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--family-weights ai=0.5,physics=0.5` | family probability masses, must sum to 1; defaults to member shares |
| `--gpu-uuid GPU-UUID` | physical GPU UUID to lock for a one-card run. With [devices] count > 1 use ids in CUDA_VISIBLE_DEVICES order |
| `--health-debug` | enable debug phase health attribution hooks |
| `--history-compression {deflate,none}` | history frame storage: deflate (default; lossless NetCDF-4, the same values in about a third of the disk) or none (classic CDF-2). Also GPUWM_HISTORY_COMPRESSION |
| `--hydro on\|off\|SETTINGS.toml` | hydro is opt-in: on couples it wherever a hydrofabric covers the domain, a TOML file selects settings (as on woof go); without it the run has no hydro |
| `--iau {on,off}` | with --analysis: 'on' starts from the background and forces the increment over the IAU window inside every RK stage; 'off' inserts the analysis at the start. Default: on when the bundle carries increment.nc, off otherwise |
| `--iau-boundary {background,analysis}` | with --analysis and IAU on a cold start: what the lateral boundary's first record is the coupling of. 'background' (the default, measured the smaller rim disturbance) keeps the boundary of the state the run starts from; 'analysis' rebases it onto the analysis and leaves the whole boundary zone to it |
| `--iau-fields {all,dynamics}` | with --analysis and IAU: 'all' (the default) forces every field the increment carries; 'dynamics' forces winds, theta, vapour and geopotential and puts the hydrometeors in at the window start |
| `--iau-mode {oneshot,3d}` | with --analysis: how the increment enters. oneshot = --iau off; 3d (the default with --iau on) = a held tendency over a forward window |
| `--iau-window-seconds S` | with --analysis and IAU: the window, overriding the bundle's iau.window_s |
| `--icechunk-delete-after-commit` | delete each history frame once the store has committed it, so the disk holds only the export's backlog; the model waits for space when the disk runs low (same as [output] icechunk_delete_after_commit) |
| `--icechunk-store URL` | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |
| `--keep-checkpoints N` | how many complete checkpoint sets the run keeps in its folder (default 1, enough to resume); 0 keeps every set, which a later branch or downscale from an earlier hour needs. Without it WOOF_KEEP_CHECKPOINTS decides when it is set |
| `--keep-member-files` | also keep every member's full history files; without it an ensemble keeps each member's surface fields and any-point column store |
| `--lake-state {auto,forcing,glsea,era5-land,era5,acspo-l3s,acspo-l3s-na,observed,stated}` | WRF and met_em inputs: where the lakes start from at a cold start: auto (default) requests the analysis of an automatic source that covers the domain's lakes (the NOAA GLERL Great Lakes analysis), forcing keeps the input files' own lake surface and requests nothing, or a source-table row by id |
| `--lake-state-path FILE` | WRF and met_em inputs: the acquired CF NetCDF file a --lake-state row reads, for a row with no download address |
| `--member-pool` | EXPERIMENTAL, with --wrfinput: run this one forecast as a one-member ensemble that keeps its collector fields as a member pool (OUT/member-pool/) for woof ensemble-products |
| `--members N` | make an N-member ensemble with aggregate products |
| `--met-em DIR` | WPS metgrid directory with met_em.d0*.nc and producing namelist.input; native WOOF-ArWen initialization. A nest may start later than d01 (its met_em at its own start): with fine_input_stream = 2 it is born from its parent's state then, its terrain and land state from that met_em |
| `--nn NN.toml` | opt-in neural-network column physics from the [nn] table of this TOML file (docs/nn-physics.md); mode = "tap" records a scheme's inputs and tendencies as training data and leaves the forecast unchanged; "residual" and "replace" apply a column model, which makes the run not WRF-identical |
| `--no-memory-gate` | run a case whose priced peak envelope exceeds this card's free memory anyway, as `woof go --no-memory-gate` does: the envelope is an upper bound and the card's own allocation then decides; a model state too big to build at all is still refused |
| `--no-supervise` | run the experiment in this process (escape hatch; disables fresh-process recovery and exclusive-GPU supervision) |
| `--no-verify-visuals` | skip postforecast observation verification; the physical run is unchanged (also WOOF_VERIFY_VISUALS=0) |
| `--no-wrf-hydro-gpu-exchange, --wrf-hydro-gpu-exchange` | on hex, run --wrf-hydro's conservative cell <-> LSM grid exchange on the GPU (the default on a GPU backend; the host route's words); --no-wrf-hydro-gpu-exchange keeps it on the host |
| `--outdir OUT` | wrfout output directory |
| `--output-config TOML` | Read [output] formats and icechunk_store from TOML; CLI values override it |
| `--output-format FORMATS` | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |
| `--prep-timeout SECONDS` | optional preparation heartbeat timeout; default is no timeout until integration begins |
| `--preprocess-backend {cuda,cpu,auto}` | CONFIG: where the root domain's preparation runs, overriding [case_data] preprocess_backend (default: that key, else auto, which prepares on the CPU when the card reads busy or cannot hold it); pin it so two runs you compare start from the same preparation. Nests prepare on the card either way |
| `--products` | WRF inputs: comma-separated map products, or none; 'experimental' (EXPERIMENTAL, opt-in, e.g. 'all,experimental') adds the new winter maps and the ensemble's winter types |
| `--qv-relaxation-mass {standard,step_start}` | WRF inputs only. Experimental step_start relaxes vapor with step-start dry mass. A 209 km rain band persisted in a 3 km test. Default is standard. |
| `--recipe {wofs,time-lagged,multi-model,surface-state,member-roster}` | take each ensemble member from a real source trajectory: time-lagged runs earlier cycles of the config's own source over the same window, multi-model runs the trajectories --trajectories lists, surface-state runs seeded soil moisture scales and SST offsets from [ensemble.perturbation], member-roster runs named land and fixed surface arms from [ensemble.member_variants] |
| `--restart RST` | resume from a gpuwmrst restart file written by an earlier run of the SAME config (only the forecast length / output and restart cadence and each domain's history window, history_begin_s / history_end_s, may differ); restart writing itself is the restart_interval_s config key |
| `--restart-from WRFRST` | continue a WRF run from its restart file (wrfrst_d01_<time>, any suffix): the state, physics and clock are the file's, and the namelist.input and wrfbdy_d01 beside it (or in --wrfinput DIR) supply the settings and the lateral forcing. With --run-seconds, the window after the restart instant |
| `--restart-roster JSON` | continue the exact original members from a durable ensemble restart roster |
| `--rrtmg-variant {rrtmg_legacy,rte-rrtmgp}` | WRF inputs: which scheme runs where the namelist asks for radiation 4 (RRTMG): rrtmg_legacy, the default, is WRF's own RRTMG; rte-rrtmgp is the newer RTE+RRTMGP, whose fluxes differ from WRF's. RTE+RRTMGP's radiation call costs about a third of RRTMG's (0.05 s against 0.16 s on a 251 x 201 x 50 grid) |
| `--run-seconds` | shorten a --wrfinput or --met-em run inside its forcing coverage |
| `--scale PRODUCT=MIN:MAX[:STEP]\|PRODUCT=standard` | draw PRODUCT on a fixed colour scale, in the units its colour bar shows: PRODUCT=MIN:MAX (about 20 bands), PRODUCT=MIN:MAX:STEP, or PRODUCT=standard for its standard scale with nothing fitted (all=standard: every product). Repeat for more products, e.g. --scale 2m_temperature=25:55:1. Without it a map whose scale follows its field is held, for the whole run, on the scale its first frame set (<run folder>/colour-scales) |
| `--snow-da {off,oi}` | WRF inputs: 'oi' analyses WIS2 SYNOP snow depth onto the input's snow before the forecast (2-D optimal interpolation, Brasnett 1999; not WRF), a cycled leg's surface step; default off |
| `--soil-source DIR` | WRF inputs: original met_em and Vtable directory for automatic soil-water recovery; defaults to the input directory |
| `--strip-child-dt SECONDS` | align the strip to an independent child step (decimal or fraction, e.g. 4/3) |
| `--strip-point LAT,LON,NX,NY,RATIO` | save a strip centred like downscale --point with a fixed --child-size |
| `--strip-start-seconds` | start strip output this many seconds after the parent starts |
| `--strip-steps` | write every N parent steps (default fits the remaining forecast in intervals up to 60 s, minimum one step; on a variable clock N counts the configured step) |
| `--supervisor-max-restarts N` | fresh-process recovery attempts (default 3) |
| `--thompson-version {wrf_461,wrf_44}` | WRF inputs: override the classic Thompson generation selected from producer TITLE |
| `--tiles {on,auto}` | met_em and WRF inputs: write [tiles] mode into the run's configuration, as woof downscale --tiles does: 'on' always streams each domain through host memory a tile at a time, 'auto' streams a domain only when tilestream.autoplan says the card cannot hold it. Absent: no [tiles] table (a CONFIG carries its own) |
| `--tiles-vram-gib GIB` | with --tiles: the card memory the tile planner may use ([tiles] vram_budget_bytes), for a card shared with other work; absent, all of its free memory |
| `--trajectories FILE` | the multi-model member list: a JSON or TOML file of {source, cycle[, member]} entries, one per member (selects --recipe multi-model) |
| `--units {auto,us,metric}` | the units of every map: us (F, inches), metric (C, mm, cm of snow), or auto (default): US units for a run in the United States and metric units everywhere else. Wind stays in knots |
| `--urban-fvg` | WRF inputs: vegetated ground fraction of the canyon, 0 to 1 (default: the table's); needs --urban-ucm-generation wrf_480 and does not by itself turn on the tree solve |
| `--urban-table-dir` | WRF inputs: folder of URBPARM tables to use in place of the bundled ones; their hashes bind the restart identity |
| `--urban-treeoption {0,1}` | WRF inputs: WRF 4.8 URBPARM TREEOPTION override (default: the table's); 1 runs the vegetation and tree solve; needs --urban-ucm-generation wrf_480 |
| `--urban-ttscheme {0,1}` | WRF inputs: WRF 4.8 URBPARM TTscheme override (default: the table's): 0 diagnoses the tree temperature, 1 carries it as a prognostic; needs --urban-ucm-generation wrf_480 |
| `--urban-ucm-generation {wrf_471,wrf_480}` | WRF inputs: single-layer urban numerical generation (omitted: wrf_471 unless the input names one; wrf_480 adds the vegetated canyon ground and tree physics of WRF 4.8) |
| `--vertical-grid` | met_em: native, wrf-auto, or explicit:PATH eta grid |
| `--vertical-levels` | met_em: requested level count for the selected vertical grid |
| `--vram-gib` | card capacity in GiB for tiled execution |
| `--waves {on,off}` | couple spectral ocean waves on the parent grid (default off) |
| `--waves-options JSON` | wave source_pack, nf, nd, coarsening, interval_seconds, render_interval_seconds, roughness_feedback and stations |
| `--wrf-hydro HYDRO.NAMELIST` | couple WRF-Hydro's routing (the opt-in under optional/wrf_hydro, WOOF_ENABLE_WRF_HYDRO=1) to the LSM as WRF built with WRF_HYDRO does, from this hydro.namelist; distinct from --hydro (NextGen) |
| `--wrf-hydro-output DIR` | where --wrf-hydro writes frxst_pts_out.txt and its CHRTOUT/RTOUT files (default: wrf_hydro_output in the working directory) |
| `--wrf-hydro-version {wrf_481,wrf_471}` | the WRF-Hydro tree --wrf-hydro follows: wrf_481 (WRF 4.8.1's hydro/, the default: a reservoir reach on Route_Link reaches passes its outflow downstream) or wrf_471 (WRF 4.7.1's, which overwrites that outflow with zero) |
| `--wrfinput DIR` | WRF real.exe directory containing wrfinput_d0*, wrfbdy_d01 and producing namelist.input (instead of CONFIG) |

## `woof run-plan`

| argument | what it does |
|---|---|
| `[PLAN.json]` | a gpuwm.run-plan.v1 document: which route to execute, which config to execute it with, and where the outputs land |

| option | what it does |
|---|---|
| `--catalog` | print the renderer's product catalog as one JSON document -- what may be put in the render_products run option, and in local_run the products a local run can draw -- and run nothing; needs no plan, and a PLAN narrows local_run to that run's length |
| `--estimate` | print this plan's VRAM estimate, output-frame counts, download and disk bytes as one JSON document, and run nothing |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--no-probe` | with --readiness: compute the schedule from the source table only and ask no host |
| `--no-readiness` | with --probe, report the device inventory only: the NVML-only half, safe to poll on a card that is busy |
| `--physics-profiles` | print the per-source physics menu as one JSON document -- every registered source crossed with every shipped physics suite, saying which pairings this product can actually prepare, why each refused one is refused, which suite that source's bare run binds, and which suites run shortwave with longwave off -- and run nothing; needs no plan |
| `--probe` | print this machine's device inventory and runtime-estate readiness as one JSON document; needs no plan. The device inventory is NVML only and creates no CUDA context; the readiness half runs `woof doctor`'s checks, which verify by execution and do create one |
| `--readiness` | print gpuwm.readiness.v1 for the window this plan fetches and run nothing: exit 0 ready (or nothing to probe), 75 not yet (with expected_ready_at and retry_after_seconds), 2 refused (the window can never start) |
| `--resolve` | print the fully resolved configuration plus every automatic resolution as one JSON document, and run nothing |
| `--sources` | print the source registry as one JSON document -- every registered source, what each one's row declares, and which run-plan route can drive it from an intent -- and run nothing; needs no plan |

## `woof scoreboard`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--request` | woof.scoreboard.request.v1 JSON request for the Rust scorer |

## `woof sensitivity`

| argument | what it does |
|---|---|
| `[case]` | a built-in case (storm32, storm32-radstep, storm32-diff6off, storm64, storm32-msf, storm48-real, storm48calm-real, storm48calm-real-diff6off, les-smag-kessler, les-smag-thompson, les-tke-kessler, les-tke-thompson, les256-smag-kessler, les256-smag-thompson, les256-tke-kessler, les256-tke-thompson, les48-smag-kessler, les48-smag-kessler-diff6off, les48-smag-thompson, les48-smag-thompson-diff6off, les48-tke-kessler, les48-tke-kessler-diff6off, les48-tke-thompson, les48-tke-thompson-diff6off) |

| option | what it does |
|---|---|
| `--ad-grad-prec {auto,f32,f64}` | regional: the arithmetic of the derivative: f32 (single: a third of the time and two thirds of the card memory on a card that is slow in double), f64 (double), or auto: f32 on a card whose double rate is 1/16 of its single rate or less, f64 elsewhere. Default: WOOF_AD_GRAD_PREC, then auto. The forecast is the same bytes in each (docs/adjoint.md, 'Single-precision derivative') |
| `--allow-unproven-arch` | accepted and changes nothing since 3.0.11 (except for a kernel whose own check failed on this architecture, which it runs anyway): an architecture the derivative kernels were not measured on runs with one log line; woof adjoint-test CASE is its check |
| `--at LAT,LON` | average the measure within --radius-km of this point instead of index ranges (a real domain) |
| `--box SOUTH,NORTH,WEST,EAST` | average the measure over this latitude and longitude box instead (a real domain) |
| `--check {on,off}` | on (default): run the window again from the start moved along the gradient, both ways (four plain forecasts of the window), and print how far the gradient predicts the forecast's change; off skips it |
| `--checkpoints {card,host}` | where --slots keeps its stored states (default card) |
| `--cloud-fraction {live,held}` | live (default): radiation's cloud fraction is differentiated; held: an approximation that omits the sensitivity of radiation to cloud fraction |
| `--damping TAU_S` | after each step, multiply the cotangents by exp(-dt / TAU_S) |
| `--diff6-limiter-width W` | smooth the 6th-order filter's limiter in the derivative with width W (0, the default, is the exact derivative; docs/adjoint.md) |
| `--eddy-viscosity SCALE` | multiply the diffusion operators' eddy viscosity by SCALE (>= 1) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--filter6 SCALE` | multiply the 6th-order filter's coefficient by SCALE (>= 1) |
| `--held SWITCH[,SWITCH]` | hold these switches in the derivative (pbl_top, cloud_top_mixing, limiters, microphysics, radiation; docs/adjoint.md 'Held switches'), or exact for none (the default) |
| `--held-radiation {allow,refuse}` | for scripts written before gpuwm 3.1: every window runs (allow); refuse stops and says so |
| `--lowpass GAMMA` | after each step, a spectral low-pass exp(-GAMMA (k/k_nyquist)^4) on the cotangents (periodic domains) |
| `--maps DIR` | draw maps into DIR (a real domain): for each of 1 K warmer, 1 g/kg moister and 1 m/s more wind along the rows and the columns in the lowest 3 km over a 27 km square, the change of the measure; and the measured quantity at the window's end; with sensitivity.nc beside them |
| `--measure NAME[:ranges]` | what J averages at the window's end: rain (on the ground during the window, mm), t2, q2, u10, v10, wind10, gust, refl (largest radar reflectivity of the column, dBZ), with NAME:j0-j1,i0-i1 for a box of rows and columns; or a prognostic field (thp, qv, u ...), with FIELD:k0-k1,j0-j1,i0-i1 (inclusive index ranges) |
| `--minutes` | window length in minutes (or --steps) |
| `--out` | output file (.npz) |
| `--radius-km` | with --at: the radius, km (default 25) |
| `--sgs-k {exact,held}` | held: the diffusion operators hold the eddy viscosity at its forward value |
| `--slots` | store this many model states and recompute the rest (checkpoint schedule) |
| `--spinup STEPS` | with --wrfinput: engine steps run from the folder's start before the window (default 0; nothing is recorded over them) |
| `--steps` | window length in steps (or --minutes) |
| `--suite SUITE` | gfs_v17 (experimental): the gradient of a GFS v17 forecast window, which runs in woof hex: the command and every word after 'sensitivity' go to 'woof hex sensitivity' (its own options: --metric, --steps, --row and the rest; woof hex sensitivity --help), and its exit status is this command's. Needs woof hex installed beside woof |
| `--trace-ice Q` | where a cell holds less than Q kg/kg of cloud ice, take Thompson's derivative to it at Q (the default is 1e-6 with Thompson; 0 is the exact derivative, which can grow without bound over long moist windows; 1e-6 is the amount checked; docs/adjoint.md) |
| `--wrfinput DIR` | a WRF real-data start folder (wrfinput_d01, wrfbdy_d01, namelist.input), as woof run --wrfinput takes; read with RTE+RRTMGP radiation (--rrtmg-variant rte-rrtmgp), the only radiation the adjoint differentiates. One domain, a cold start and the supported suite; anything else is refused by name before the card is used |

## `woof setup`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--from DIR` | stage the bridge and table artifacts from a local directory instead of downloading (offline installs); verification is identical. Does not apply to --with-geog, which has its own --source |
| `--with-earth2` | also build the managed Earth2Studio environment (torch, earth2studio with the fcn3, cyclone and diagnostic extras) and the TempestExtremes tools that woof tc-tracks and woof earth2-diagnose run; several GB of wheels, built at WOOF_EARTH2_ENV (default ~/.local/share/woof/earth2-env) |
| `--with-geog` | also stage the WPS_GEOG static geography (~2.2 GB compressed, ~32 GB unpacked); the size is printed before anything downloads |

## `woof sim`

| argument | what it does |
|---|---|
| `PREPARED_ROOT` | a prepared tree written by `woof prep --output-root`, by the rw-wps console script, or by `woof go`'s preparation stage |

| option | what it does |
|---|---|
| `--arwen-plus` | EXPERIMENTAL: WOOF-ArWen+, the fused fast paths, on every domain whose configuration they hold; a run they hold no part of is refused by name before anything is fetched (docs/arwen-plus.md). The same as ARWEN_PLUS=1 |
| `--devices N` | resident slab count; replaces [devices] count (on a tree, for every grid [devices] domains names) |
| `--devices-table JSON` | [devices] table as JSON (count, grid, ids, transport, and on a tree domains); validated by the runner, without modifying the prepared configuration or its digests |
| `--edge-hold KM` | Override the prepared root's hydrometeor envelope in km. Zero preserves the linear boundary tables. |
| `--experiment-config TOML` | the experiment TOML this preparation was bound to (the tree runner binds its digest; the single-domain runner binds it through the proof) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--health-debug` | write per-step health diagnostics with the prepared hierarchy runner |
| `--hosts HOST:CARDS,...` | EXPERIMENTAL: run the [devices] split's ranks on several machines, e.g. hostA:0-7,hostB:0-7: one rank per card listed, the first host is this one, the others are started over ssh with the same command and need the same installation and inputs at the same paths and NCCL (nvidia-nccl-cu13); replaces [devices] count and ids |
| `--icechunk-delete-after-commit` | delete each history frame once the store has committed it, so the disk holds only the export's backlog; the model waits for space when the disk runs low (same as [output] icechunk_delete_after_commit) |
| `--icechunk-store URL` | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |
| `--io-mode {history}` | history output (the only mode this seam offers; `--io-mode none` is a runner-level diagnostic, reachable through --print-command) |
| `--keep-checkpoints N` | how many complete checkpoint sets the run keeps in its folder (default 1, enough to resume); 0 keeps every set, which a later branch or downscale from an earlier hour needs. Without it WOOF_KEEP_CHECKPOINTS decides when it is set |
| `--no-memory-gate` | restore a forecast whose priced peak envelope exceeds this card's free memory anyway, as `woof go --no-memory-gate` does: the envelope is an upper bound and the card's own allocation then decides; a model state too big to build at all is still refused |
| `--no-verify-visuals` | skip postforecast observation verification; the physical run is unchanged (also WOOF_VERIFY_VISUALS=0) |
| `--outdir DIR` | where this forecast's output goes. By default it is the parent of one timestamped run folder per forecast, so running the same prepared tree twice never merges two runs' wrfout frames and report.json. Point it at an existing run-... folder and that folder is used as given -- and refused if a forecast is already in it |
| `--output-config TOML` | Read [output] formats and icechunk_store from TOML; CLI values override it |
| `--output-format FORMATS` | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |
| `--physics-profile ID` | optional assertion that the hash-bound experiment IS this shipped suite; omitted, the experiment's own suite runs as written |
| `--print-command` | print the exact runner command, with every digest filled in, and exit without running it -- the documented boundary a third-party script writes to. The --outdir in that line is this run's own timestamped folder, named but not created: asking the question spends nothing, and the runner makes the directory when you run the line. The line is quoted for PowerShell on Windows and for a POSIX shell elsewhere |
| `--progress-format {text,jsonl,off}` | how the run reports progress. Omitted, the runner's own default applies, which is the WRF-shaped `Timing for main:` line per step per domain on this terminal -- watching it run is the reason to run the stage alone. `jsonl` is what `woof go` passes, because it owns the runner's stdout; pass it here when you are hosting this stage the same way |
| `--radar-heating-table JSON` | [radar_heating] as JSON: radar latent heating windows for the first active_minutes of the run, without editing a prepared configuration |
| `--render-dir DIR` | picture directory (default OUTDIR/png); ignored without --render-products |
| `--render-products SPEC` | render selected products from every committed history frame of every grid as it lands, while the forecast runs: comma-separated catalog selectors, 'all', or 'none'. Omitted means no rendering |
| `--restart RST` | resume a prepared single-domain checkpoint or any member of a hierarchy checkpoint set into a fresh output folder; the runtime validates config, inputs and checkpoint identity without changing settings |
| `--run-stamp {on,off}` | put this run's wrfout, report.json and receipts in its own timestamped folder under --outdir (default on): --outdir/run-<YYYYMMDD>-<HHMMSS>Z_i<YYYYMMDD><HHMM>Z/ (launch instant UTC, then the model initialisation time; the _i part is omitted when the run's init time cannot be read). Successive runs of one configuration then never overwrite or interleave each other. 'off' writes straight into --outdir, which is what releases up to 2.4.1 did; it is kept only for a consumer still written against that and is a workaround, not a supported alternative |
| `--runner {auto,single,tree}` | which runner arm to use. 'auto' (default) reads it off the bundle's own schema and domain count; the explicit values exist for a caller who knows better and wants to be refused precisely when they do not |
| `--sealed-forcing-extension` | use the existing prepared-tree append-only forcing prefix contract when writing or restoring checkpoints |
| `--simulated-radar-table JSON` | [simulated_radar] options as JSON; overrides output options without editing a prepared configuration |
| `--stream-init {auto,resident,store}` | single-domain streamed initialization: auto prices both roads; resident or store forces that road |
| `--tiles JSON` | single-domain streaming override as a JSON [tiles] mapping; validated by the runner, without modifying the prepared configuration or its digests |
| `--waves {on,off}` | couple spectral ocean waves on the parent grid (default off) |
| `--waves-options JSON` | wave source_pack, nf, nd, coarsening, interval_seconds, render_interval_seconds, roughness_feedback and stations |
| `--wps-namelist WPS` | the namelist.wps this preparation consumed; required for a single-domain forecast, unused by the tree runner |

## `woof simulated-radar`

| argument | what it does |
|---|---|
| `[history ...]` | history files or run directories |

| option | what it does |
|---|---|
| `--band {S,C,X}` | override the site band |
| `--config` | TOML with a [simulated_radar] table |
| `--describe` | inspect installed native capabilities, accepted inputs and routes as JSON |
| `--estimate` | report native scan dimensions and memory admission without generating radar |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--formats` | comma-separated output formats |
| `--input-kind {wrf,native-columns}` | full WRF histories or native-atmosphere.columns/v1 transports |
| `--list-sites` | show simulation sites and world reference rows with band metadata |
| `--outdir` | run root receiving radar/manifest.json |
| `--sites` | auto or comma-separated radar IDs |
| `--timing {history,scan}` | history scans each saved snapshot; scan lets rays use neighboring history times (overrides the --config table; default history) |
| `--wavelength-mm` | select legacy S at 107.068735 mm or a 53.5/33.3 mm C/X table |

## `woof solar`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof solar catalog`

Takes no options of its own.

## `woof solar fetch-observations`

| option | what it does |
|---|---|
| `--date` | the UTC day to fetch, YYYY-MM-DD, 2015 or later |
| `--directory` | the station's archive folder (SURFRAD needs it) |
| `--network {surfrad,solrad}` | the NOAA radiation network: surfrad or solrad |
| `--out` | folder the day's file and its acquisition receipt are written to |
| `--prefix` | the station's file prefix in the archive |

## `woof solar nsrdb`

| option | what it does |
|---|---|
| `--end` | last UTC time; a date alone takes in the whole day |
| `--out` | the NetCDF file to write |
| `--sites` | CSV with columns name,lat,lon |
| `--start` | first UTC time |
| `--store` | the NSRDB store to read (default: %(default)s) |

## `woof solar products`

| option | what it does |
|---|---|
| `--out` | folder for the products and the request written for them |
| `--products` | comma-separated solar slugs; default all |
| `--request` | a native solar request JSON to run instead of --wrfout and --out |
| `--systems` | a JSON file of PV systems to compute power for |
| `--wrfout` | the history files to compute and draw from |

## `woof solar score`

| option | what it does |
|---|---|
| `--mode {instant,interval_mean}` | compare at each time, or averaged over each model window (default: what the model series says it is) |
| `--model` | NetCDF series of the model |
| `--obs` | NetCDF series of the observations |
| `--out` | the JSON file to write |

## `woof soundings`

| argument | what it does |
|---|---|
| `run` | single run, ensemble member folder, wrfout, or rw-store folder |

| option | what it does |
|---|---|
| `--columns DIR` | write the run's any-point column store into DIR instead of pictures (no --point needed) |
| `--domain` | domain identifier to select; for a global run, the grid to draw from (default: the finest one that covers each point) |
| `--every-minutes` | with --columns: only valid times on this cadence |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--interval-minutes` | profile cadence from first available valid time (default hourly) |
| `--mode` | mean, all (members + P10-P90), members (every member, one picture each), or a member directory ID; repeat. Exactly what is named is drawn (default mean and all, and members for an ensemble run) |
| `--out` | render root (default RUN/render) |
| `--point, --station` | LAT,LON, NAME=LAT,LON, an airport's ICAO or IATA code (KOUN, OUN), a sounding site's WMO number (72357), or an ID in --stations; repeat for multiple points |
| `--series STORE` | fold a column store's hourly files into each fixed grid's point-forecast time series file (STORE/<domain>/series.wser); the run argument is ignored |
| `--setting KEY=VALUE` | website window setting, e.g. theme=light, parcel=ml, brand=..., init=2026-10-22T00:00Z (the lead's start) |
| `--stations` | JSON station catalogue: {"ID": [lat, lon]}; its IDs come before the built-in airports and sounding sites |
| `--threads` | CPU workers (default 4 for pictures, every core for --columns) |

## `woof source-intermediate`

| option | what it does |
|---|---|
| `--accept-licence LICENCE` | explicitly accept a model row's exact restricted/unresolved weight licence; repeat for multiple licences |
| `--coverage {global,regional}` | global (default) or regional; regional allows --target-area |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--fetch-dir` | a `woof fetch` output folder: its manifest's prep block names the inputs, the supplements and the source |
| `--input` | a source file to compose; repeat for each file |
| `--member` | the frame's ensemble member (the GRIB member number the compose decodes) that the WPS export selects |
| `--member-identity` | also seal --member into the input manifest under this identity policy (mapped_authoring); without it the member only selects the composed frame |
| `--out` | the WPS file (one valid time) |
| `--out-dir` | write PREFIX:YYYY-MM-DD_HH per valid time here |
| `--prefix` | file name prefix of the WPS files written to --out-dir (default MET) |
| `--profile` | packaged composition profile (overrides the source default) |
| `--soil-set {nodes,layers}` | soil levels to write: layers (default) or the source's own nodes |
| `--source` | source registry name, including earth2-<table key> |
| `--storm-center LAT,LON` | vitals/tracker storm center in degrees |
| `--storm-merge SOURCE` | inner-core donor source; opt-in balanced initialization |
| `--storm-merge-grid SOUTH,WEST,DEGREES,NX,NY` | initialization lattice; background is resampled before insertion |
| `--storm-merge-input FILE` | a donor source file (repeatable; required with --storm-merge): the files the donor source's ordinary fetch writes |
| `--storm-merge-into-member` | the background is one ensemble member and the donor a deterministic core: each member takes the same inner core and keeps its own environment |
| `--storm-merge-perturb-member K/N` | TC-VP1: member K of an N-member ensemble takes its own balanced perturbation of the merged core (intensity, RMW, position) drawn from the packaged table |
| `--storm-merge-perturb-row ROW` | row of woof/data/tc/vortex_perturbation.json (default: default) |
| `--storm-merge-perturb-table TABLE.json` | a vortex perturbation table other than the packaged one |
| `--storm-merge-perturb-vitals VITALS.json` | tc-vitals/1 document (rw_tc_vitals) whose record at the initial time centres the draws |
| `--storm-merge-radius-km` | radius around --storm-center inside which the donor core replaces the background whole (default 150 km) |
| `--storm-merge-supplement ROLE=FILE` | a supplementary donor file under the role its packaged composition names (repeatable) |
| `--storm-merge-width-km` | width of the ring outside that radius over which the donor blends smoothly into the background (default 150 km) |
| `--supplement ROLE=FILE` | an extra file for one role of the composition, ROLE=FILE; repeatable |
| `--target-area` | target coverage SOUTH,WEST,NORTH,EAST with source-grid halo |
| `--target-latlon SOUTH,WEST,DLAT,DLON,NX,NY` | a regional run's regular lat-lon box: compose over its window and resample onto it |
| `--target-support` | mesh support contract for this lattice (cell and edge interpolation) |
| `--target-support-sha256` | caller-authenticated support contract digest |
| `--valid-time` | frame time YYYY-MM-DDTHH:MM:SS (repeat for several; with --out-dir and none given, every composed valid time) |
| `--vortex-init {off,relocate}` | TC initial vortex: relocate = relocation and intensity correction toward TC vitals |
| `--vortex-size-change-limit FRACTION` | largest RMW change of one relocation (default 0.15, the published per-cycle bound) |
| `--vortex-vitals VITALS.json` | tc-vitals/1 document (rw_tc_vitals) holding the record at the initial time |
| `--work-dir` | folder for the composition's working files |
| `--workers` | parallel workers for the composition (default 4) |

## `woof sources`

| argument | what it does |
|---|---|
| `[ID]` | print ONE row in full, named by its registry id or any alias it declares (omit for the listing) |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--json` | emit the registry document instead of the table -- the gpuwm.run-plan.sources.v1 schema, narrowed to the one row when ID is given |

## `woof spacewx`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof spacewx aurora`

| option | what it does |
|---|---|
| `--count` | number of times (default 1) |
| `--dlat` | grid spacing in latitude, deg (default 1) |
| `--dlon` | grid spacing in longitude, deg (default 2) |
| `--energy` | with a solar wind, add OVATION Prime 2010 energy and number fluxes and hemispheric power, and with OMNI2 the Knipp et al. 2004 Joule power |
| `--indices` | observed Kp: 'gfz' (fetched, CC BY 4.0) or a file in GFZ's format |
| `--kp` | a fixed Kp (0-9) |
| `--observed-al` | with an OMNI2 solar wind, drive the oval with the observed AL instead of Kp |
| `--out` | write the fields to this .npz (receipt beside it) |
| `--ovation` | OVATION Prime coefficients: the distribution's zip or its premodel directory (default: the pinned zip, fetched) |
| `--solar-wind` | Kp estimated from the solar wind: 'omni' (NASA SPDF OMNI2, fetched), 'swpc' (NOAA real time, last 24 h) or OMNI2 file(s) joined by ':' |
| `--step-hours` | hours between times (default 1) |
| `--time` | first valid time, ISO UTC (2024-05-10T18:00Z) |

## `woof spacewx ionosphere`

| option | what it does |
|---|---|
| `--alt-max` | TEC integration top, km (default 2000) |
| `--alt-min` | TEC integration floor, km (default 60) |
| `--cells` | TEC integration cells (default 1940) |
| `--count` | number of times (default 1) |
| `--dlat` | grid spacing in latitude, deg (default 2.5) |
| `--dlon` | grid spacing in longitude, deg (default 5) |
| `--f107` | a fixed F10.7 (sfu) instead of the index record |
| `--f107-mode {daily,81day}` | previous day's F10.7obs, or its trailing 81-day mean (default) |
| `--indices` | 'gfz' (fetched, CC BY 4.0) or a file in GFZ's Kp/ap/F10.7 format |
| `--maps {ccir,ursi}` | foF2 map family (default ccir) |
| `--out` | write the fields to this .npz (receipt beside it) |
| `--step-hours` | hours between times (default 1) |
| `--storm` | apply woof's storm-time correction to foF2 (filtered ap from the index record) |
| `--storm-fit` | a storm-time fit file (default: the shipped one) |
| `--time` | first valid time, ISO UTC (2024-05-10T18:00Z) |

## `woof spacewx particles`

| option | what it does |
|---|---|
| `--count` | number of times (default 1) |
| `--electron-energy-flux` | auroral electron energy flux, erg cm-2 s-1 (OVATION Prime's eflux): adds its ion-pair rates (Fang et al. 2010) at the levels |
| `--electron-mean-energy` | auroral electron mean energy, keV (OVATION Prime's mean_energy) |
| `--electron-spectrum {maxwellian,mono}` | the electrons' spectrum: Maxwellian of that mean energy (default) or monoenergetic |
| `--levels` | pressure levels, hPa (default 0.01 0.1 1 10 50 100) |
| `--out` | write the profiles and receipt to this .json |
| `--source` | 'omni' (NASA SPDF OMNI2, fetched), 'swpc' (GOES via NOAA SWPC, the last 3 days), OMNI2 file(s) joined by ':', or 'none' (electrons only) |
| `--step-hours` | hours between times (default 1) |
| `--time` | first valid time, ISO UTC (2012-01-24T00:00Z) |

## `woof spectral`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof spectral check`

| argument | what it does |
|---|---|
| `RECEIPT.json` | the spectral receipt to validate |

| option | what it does |
|---|---|
| `--rehash-inputs` | also rehash the input files the receipt names |

## `woof spectral cross-box`

| argument | what it does |
|---|---|
| `RECEIPT.json` | the first box's spectral receipt |
| `OTHER-RECEIPT.json` | the second box's spectral receipt |

| option | what it does |
|---|---|
| `--tolerance` | override the declared tolerance (1e-12); the default is measured, so a campaign widening it says why in its record |

## `woof spectral pins`

Takes no options of its own.

## `woof spectral plot`

| argument | what it does |
|---|---|
| `RECEIPT.json` | the spectral receipt to draw |

| option | what it does |
|---|---|
| `--output-dir DIR` | folder for the plots and their manifest.json |

## `woof spectral register`

| argument | what it does |
|---|---|
| `SPEC.toml` | the comparison spec: bands, fields, files and gates |

| option | what it does |
|---|---|
| `--output REGISTRATION.json` | where the self-hashed registration is written |

## `woof spectral run`

| argument | what it does |
|---|---|
| `SPEC.toml` | the comparison spec: bands, fields, files and gates |

| option | what it does |
|---|---|
| `--plot-dir DIR` | also draw the receipt's spectra into DIR, with a manifest.json |
| `--receipt RECEIPT.json` | where the self-hashed receipt with the verdict is written |
| `--registration REGISTRATION.json` | where the registration is written, before any model output is opened |

## `woof spectral score`

| argument | what it does |
|---|---|
| `REGISTRATION.json` | a registration from woof spectral register |

| option | what it does |
|---|---|
| `--output RECEIPT.json` | where the self-hashed receipt with the verdict is written |
| `--plot-dir DIR` | also draw the receipt's spectra into DIR, with a manifest.json |

## `woof spectral-op`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof spectral-op benchmark`

| option | what it does |
|---|---|
| `--backend {numpy,cupy}` | numpy (default, CPU) or cupy (GPU) |
| `--dx-m` | grid spacing west to east in metres (default 3000) |
| `--dy-m` | grid spacing south to north in metres (default 3000) |
| `--levels` | vertical levels (default 32) |
| `--nx` | grid points west to east (default 512) |
| `--ny` | grid points south to north (default 384) |
| `--output` | also write the JSON result to this file |
| `--repeats` | timed repeats of each control (default 5) |

## `woof spectral-op calibrate`

| option | what it does |
|---|---|
| `--dt-s` | the time step in seconds of one call |
| `--input` | the band power ratios JSON: a list, or an object with a bands list, of wavelength_m, power_ratio and optional weight |
| `--output` | the JSON file the fitted proposal is written to |
| `--protect-wavelength-m` | leave wavelengths at or above this many metres undamped in the fit |

## `woof spectral-op check`

| argument | what it does |
|---|---|
| `receipt` | the step receipt JSON to validate; its SHA-256 is printed |

Takes no options of its own.

## `woof spectral-op pins`

Takes no options of its own.

## `woof spectral-op response`

| option | what it does |
|---|---|
| `--dt-s` | the time step in seconds of one call |
| `--e-fold-time-s` | the e-folding time in seconds of the reference wavelength |
| `--maximum-damping-fraction` | the largest fraction of amplitude one call may remove, 0 to 1 (default 1) |
| `--maximum-wavelength-m` | the longest wavelength in metres of the log-spaced set (default 3000000) |
| `--minimum-wavelength-m` | the shortest wavelength in metres of the log-spaced set (default 3000) |
| `--order` | hyperdiffusion order, 1 to 8: 1 is Laplacian, 2 fourth order, 3 (default) sixth order |
| `--output` | also write the JSON result to this file |
| `--protect-wavelength-m` | leave wavelengths at or above this many metres undamped, with a ramp to the reference wavelength |
| `--reference-wavelength-m` | the wavelength in metres whose amplitude e-folds in --e-fold-time-s |
| `--samples` | wavelengths in the log-spaced set (default 64) |
| `--wavelength-m` | a wavelength in metres to report; repeatable; without it, --samples wavelengths are spaced evenly in log |

## `woof speedrun`

| argument | what it does |
|---|---|
| `[COURSE]` | the course id to run (`--list` shows them). A course is a row in the shipped course table plus its two asset files; adding one is table work |

| option | what it does |
|---|---|
| `--cold-cache-dir DIR` | EMPTY this directory and point CUPY_CACHE_DIR at it for the run, so a cold-cache record can be set on a machine whose own cache is warm. Only a directory that is absent, empty, or already a CuPy kernel cache is emptied; anything else -- and the inherited cache, the working directory and your home directory by name -- is REFUSED rather than deleted |
| `--compare ('A', 'B')` | compare two records. REFUSED, by name, when they are not records of the same course, the same product set and the same compile mode |
| `--compile-mode {cold,warm}` | which kernel-cache class this record belongs to (default: whatever the course declares). The door MEASURES the cache before the clock starts and refuses a mismatch, because the one-time NVRTC compile is roughly a minute and it is always inside the clock -- a cold record and a warm record are different records and are never compared |
| `--determinism ('ARM_A', 'ARM_B')` | the dual-run byte screen: two capsules from two runs of one course on one machine. These cards carry no ECC, so this is the only thing that may set a determinism claim |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--geog-root DIR` | staged WPS_GEOG tree (default: the one `woof fetch-geog` stages into) |
| `--json` | with --list, emit the table as JSON, including each course's digest and product-set digest |
| `--leaderboard CAPSULE` | emit the SPEEDRUN.md tables for these capsules, one table per comparability class |
| `--list` | list the courses, their product sets and the off-the-clock command that stages each course's bytes |
| `--out DIR` | where the run tree and the capsule go (default speedrun/<course>). The capsule is written as speedrun-capsule.json inside the run's own timestamped folder |
| `--staged DIR` | the directory holding this course's already-staged input bytes. Required to run a course: the clock starts here, so the download must have happened before the door is called |
| `--verify CAPSULE` | verify one capsule's seal and evidence and print its record line, instead of running anything |

## `woof sref`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof sref arw-config`

| option | what it does |
|---|---|
| `--cycle` | SREF cycle YYYYMMDDHH (03, 09, 15 or 21 UTC) |
| `--data-dir` | folder the configuration fetches its source data into |
| `--geog-root` | geography folder written into the configuration (default: the staged WPS_GEOG tree) |
| `--history-interval-s` | seconds between history files (default 3600) |
| `--members` | comma list (default: all 13 ARW members) |
| `--out` | the ARW ensemble configuration file to write |

## `woof sref nmb-roster`

| option | what it does |
|---|---|
| `--out` | the NMMB member roster JSON to write |

## `woof sref products`

| option | what it does |
|---|---|
| `--cycle` | SREF cycle YYYYMMDDHH (03, 09, 15 or 21 UTC) |
| `--device` | card number for the product files |
| `--hours` | last hour (default: what the run holds) |
| `--members` | comma list (default: all 13 ARW members) |
| `--out` | folder for the configuration, the run and the grid 212 files |
| `--run` | the run folder |

## `woof sref run`

| option | what it does |
|---|---|
| `--cycle` | SREF cycle YYYYMMDDHH (03, 09, 15 or 21 UTC) |
| `--device` | card number for the product files |
| `--dry-run` | write the config and print the plan; run nothing |
| `--geog-root` | geography folder for the members' preparation (default: the staged WPS_GEOG tree) |
| `--hours` | run length in 3 h steps (default 87, NCEP's own) |
| `--members` | comma list (default: all 13 ARW members) |
| `--out` | folder for the configuration, the run and the grid 212 files |

## `woof sref rw-href-sources`

| option | what it does |
|---|---|
| `--out` | the rw-href sources JSON to write |

## `woof sref table`

Takes no options of its own.

## `woof standby`

| option | what it does |
|---|---|
| `--cycle` | the analysis cycle to wait for, YYYY-MM-DDTHH, or next (the default): the source's next cycle hour after now |
| `--data-dir` | use the files in DIR that match this run, as on woof go |
| `--devices` | cards the forecast runs on; replaces the recipe's [devices] count |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--fetch-workers` | parallel downloads for the analysis and its companion files (default 8) |
| `--geog-root` | override the geography tree, as on woof go |
| `--hours` | forecast length in hours (default: the recipe's) |
| `--hydro auto\|off\|SETTINGS` | hydro coupling: auto (the default) leaves it to the decision woof go makes, off turns it off, a settings TOML couples it with those settings |
| `--outdir` | run folder (default standby-RECIPE-CYCLE); one that already holds a standby receipt gets a new attempt-TIME folder inside it |
| `--poll-s` | seconds between looks for the analysis file (default 3) |
| `--products, --render-products` | which products the render stage draws, spelled as on woof go --products |
| `--publish-root` | local static web root (default: the run folder's www) |
| `--recipe` | the region recipe to warm: a row of the packaged recipe table, or a recipe TOML file; it must name [fetch].initial_source |
| `--smoke` | turn on HRRR-Smoke (transported smoke, its radiative feedback, RAVE fires); with 2.9.4 a full-CONUS step on 8 RTX 5090 cards took 3.50 s with it against 0.295 s without (not timed since) |
| `--tiles {auto,on,off}` | [tiles] mode for the forecast (default: the recipe's); with --devices above 1, auto means the cards hold the domain |
| `--wait-timeout-s` | seconds to wait for the analysis file before giving up (default 7200) |

## `woof static`

| argument | what it does |
|---|---|
| `CONFIG` | experiment TOML ([experiment]/[[domain]] tables, as emitted by `woof domain` or `woof import-namelist`; config-driven runs declare their inputs in [case_data]). A legacy [run]-table RunConfig naming a registered case is also accepted. |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--output NPZ` | static-field NPZ output |

## `woof storm-detect`

| option | what it does |
|---|---|
| `--basin` | basin id in the threshold table |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--manifest` | the member manifest JSON that names each member's completed fields |
| `--out` | folder for tracks.json, tracks.csv and the receipt |
| `--reference` | a published track file to verify the candidates against; needs --reference-license |
| `--reference-license` | explicit research opt-in for the reference data licence |
| `--render` | also draw the candidate tracks |
| `--rows` | the basin threshold table (default: the bundled one) |
| `--workers` | frames processed at once (default 8) |

## `woof storm-diagnostics`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--gravity` | gravity used by the producing model for PH/PHB |
| `--heights` | geometric heights AGL in metres, comma separated |
| `--input-list` | a text file naming one history file per line |
| `--jobs` | files processed at once (default 8) |
| `--label` | the title on the pictures (default Storm diagnostics) |
| `--out` | folder for the diagnostics and pictures |
| `--render` | also draw the diagnostics |

## `woof stream`

| argument | what it does |
|---|---|
| `PLAN.toml` | strict gpuwm-stream-plan-v1 orchestration plan |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof suite`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof suite apply`

| argument | what it does |
|---|---|
| `file` | the suite TOML |

| option | what it does |
|---|---|
| `--bindings` | prepared/deployment bindings tied to the resolved suite hash |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--state-dir` | the suite's state folder: its ledger, pinned plan, receipts and status (default .suite-state) |

## `woof suite events`

| option | what it does |
|---|---|
| `--after` | print events from this sequence number on (default 0) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--follow` | keep printing new events every second until stopped |
| `--state-dir` | the suite's state folder: its ledger, pinned plan, receipts and status (default .suite-state) |

## `woof suite halt`

| argument | what it does |
|---|---|
| `row` | the suite row, by its id or its suite_row name |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--state-dir` | the suite's state folder: its ledger, pinned plan, receipts and status (default .suite-state) |

## `woof suite init`

| option | what it does |
|---|---|
| `--boxes` | comma-separated woof check --json receipts |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--output, -o` | the suite TOML file to write |
| `--region` | the region row in the suite registry the suite is written for |
| `--registry-dir` | _(accepted, but not listed by --help)_ |

## `woof suite plan`

| argument | what it does |
|---|---|
| `file` | the suite TOML |

| option | what it does |
|---|---|
| `--emit-commands` | also print the command line of each job in the 00 UTC block |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--json` | print the result as JSON |
| `--what-if` | price the suite with one edit, ROW.KEY=VALUE, and report the change in card-hours; repeatable |

## `woof suite rehearse`

| argument | what it does |
|---|---|
| `file` | the suite TOML |

| option | what it does |
|---|---|
| `--bindings` | prepared/deployment bindings tied to the resolved suite hash |
| `--cycles` | limit replay to first N cycles |
| `--days` | days of cycles to replay from --from |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--from` | the first cycle to replay, UTC; the window must be past, so its observations exist |
| `--state-dir` | the suite's state folder: its ledger, pinned plan, receipts and status (default .suite-state) |

## `woof suite resume`

| argument | what it does |
|---|---|
| `row` | the suite row, by its id or its suite_row name |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--state-dir` | the suite's state folder: its ledger, pinned plan, receipts and status (default .suite-state) |

## `woof suite run`

| argument | what it does |
|---|---|
| `[file]` | the suite TOML; omitted, the plan already pinned in --state-dir runs |

| option | what it does |
|---|---|
| `--bindings` | prepared/deployment bindings tied to the resolved suite hash |
| `--detach` | start the scheduler in the background, logging to STATE-DIR/scheduler.log, print its pid and return |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--once` | launch what is due once, publish the status and stop |
| `--poll-seconds` | seconds between scheduler passes (default 1) |
| `--resume` | continue the replay window a rehearsal left in --state-dir, when there is one |
| `--state-dir` | the suite's state folder: its ledger, pinned plan, receipts and status (default .suite-state) |

## `woof suite status`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--json` | accepted for scripts; status prints its JSON document either way |
| `--state-dir` | the suite's state folder: its ledger, pinned plan, receipts and status (default .suite-state) |

## `woof suite validate`

| argument | what it does |
|---|---|
| `file` | the suite TOML |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--json` | print the result as JSON |

## `woof surge`

| argument | what it does |
|---|---|
| `source` | a finished forecast's folder, one wrfout file with several times, or a surge case .json |

| option | what it does |
|---|---|
| `--bathymetry` | your own sea floor: NetCDF with 1-D lat and lon, metres, positive upward |
| `--datum` | its vertical datum, written into the output |
| `--domain` | which forecast grid drives it (default 1, the largest) |
| `--elevation-name` | its elevation variable (default z) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--finish` | write products and maps again from a run that already integrated |
| `--no-maps` | write the NetCDF only |
| `--out` | output folder (default: surge/ inside the forecast folder) |
| `--output-hours` | hours between water-level frames (default 1) |
| `--spacing-km` | surge grid spacing in km (default 1; the ETOPO sea floor resolves about 0.9) |
| `--water-level` | starting water level in m above the sea floor's datum, for a high tide (default 0) |

## `woof tc`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof tc curves`

Takes no options of its own.

## `woof tc decay`

| option | what it does |
|---|---|
| `--input` | the ordered track CSV |
| `--out` | the JSON file of inland wind ratios to write; an existing file is never overwritten |

## `woof tc init`

| option | what it does |
|---|---|
| `--arm` | surface exchange arm (default green-zhang): stock isftcflx=2, the option-2 neutral curve, the Bell et al. (2012) CBLAST curve (cblast), or that option-2 curve with the 2000 (bao) or 2023 (barr) spray parameterization; woof tc curves prints them |
| `--fetch-m` | fetch in metres for the parametric wave spectrum (default 100000) |
| `--horizontal-length-m` | fixed horizontal turbulence length in metres (default 0: stock) |
| `--hours` | forecast hours (default 72) |
| `--latitude` | storm centre latitude; the projection and the nests are centred on it |
| `--les` | add two following 200 m and 40 m grids inside the 1 km nest |
| `--longitude` | storm centre longitude |
| `--out` | the experiment TOML to write; an existing file is never overwritten |
| `--parent-dx-m {9000.0,12000.0}` | outer grid spacing in metres, 9000 or 12000 (default 9000), over the 3 and 1 km nests |
| `--start` | start time, ISO form (2026-09-01T00); the GEFS control cycle the inputs come from |
| `--wave-roughness` | wave-dependent momentum roughness from the fetch spectrum |

## `woof tc vortices`

| option | what it does |
|---|---|
| `--dx` | grid spacing west to east in metres, 100 at most |
| `--dy` | grid spacing south to north in metres, 100 at most |
| `--height` | the height above ground in metres of the w and vorticity planes, 0 to 3000 (default 500) |
| `--input` | the storm-diagnostics NetCDF output to search |
| `--latitude` | the storm's latitude in degrees, nonzero; its sign sets which rotation is cyclonic |
| `--out` | the JSON file of candidates to write; an existing file is never overwritten |

## `woof tc-strata`

| option | what it does |
|---|---|
| `--author-nests` | Author each selected member through cyclone-setup placement and pricing |
| `--best-track` | an observed best-track file to draw beside the plume |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--hours` | the window length in hours (default: the rule table's nest hours) |
| `--max-strata` | the most strata to split the tracks into (default: the rule table's) |
| `--member-map` | JSON mapping tracking member IDs to explicit source member tokens |
| `--out` | folder for selection.json, selected-tracks.json and the receipt |
| `--render` | also draw the weighted plume of the selected tracks |
| `--rules` | the track stratum rule table (default: the bundled one) |
| `--seed` | the random seed of the selection, so it can be repeated |
| `--select` | the number of members to select |
| `--start` | the window start, UTC (default: the first member's start) |
| `--storm {auto}` | auto: follow in each member the system setup would pick |
| `--storm-id` | the storm's id in that best-track file |
| `--target` | LAT,LON,UTC initial fix; exact common valid time, no extrapolation |
| `--tracks` | the tracked members, a gpuwm.tc-tracks.v1 JSON from tc-tracks |
| `--workers` | threads for the landfall crossings (default 4) |

## `woof tc-tracks`

| option | what it does |
|---|---|
| `--backend {wuduan,vitart,tempestextremes}` | the tracker: wuduan (default), vitart or tempestextremes |
| `--best-track` | an observed best-track file to score against, or auto to fetch it (needs --storm-id) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--hex-init` | MPAS initialization supplying static fields absent from history |
| `--hex-window` | rw_mpas_convert window, default global 0.25 degree |
| `--input` | one completed output: a history, an Earth2 export or a folder of zarr stores |
| `--manifest` | a member manifest JSON naming each member's frames |
| `--mesh` | mesh/static file for native MPAS hex --input history |
| `--out` | folder for tracks.json, tracks.csv and the receipt |
| `--render` | Draw the plume with rw_wrfbatch |
| `--storm-id` | the storm's id, such as AL092024 |
| `--track-cache` | folder for fetched best tracks (default ~/.cache/woof/cyclone-best-tracks) |
| `--track-source {auto,nhc,hurdat2,ibtracs,jtwc}` | where --best-track auto fetches from: auto (default), nhc, hurdat2, ibtracs or jtwc |
| `--workers` | frames converted and tracked at once (default: 4, or fewer cores) |

## `woof tc-verify`

| argument | what it does |
|---|---|
| `tc_verify_args ...` | everything after tc-verify, passed to the tc-verify program unchanged |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--version` | print the tc-verify version |

## `woof timeline`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof timeline project`

| option | what it does |
|---|---|
| `--deltas` | measured lane delta JSON; repeatable, omitted for baseline |
| `--output` | the projection JSON to write (default timeline-project.json) |
| `--png` | projected waterfall, for one product |
| `--reference` | gpuwm.timeline.reference.v1 JSON; repeat per product |

## `woof timeline report`

| argument | what it does |
|---|---|
| `ledger [ledger ...]` | explicit timing JSON/JSONL paths; .jsonl.gz accepted |

| option | what it does |
|---|---|
| `--cards` | allocated card count, including idle cards |
| `--output` | JSON path; defaults to timeline.json |
| `--png` | waterfall path; defaults to the JSON path with .png suffix |
| `--product` | select product metadata; no product-specific accounting |
| `--proxy-end` | explicit measured boundary as zoned UTC or Unix seconds |
| `--proxy-start` | explicit measured boundary as zoned UTC or Unix seconds |
| `--rental-id` | select one rental when a source has multiple rentals |
| `--rental-requested` | explicit measured boundary as zoned UTC or Unix seconds |
| `--rental-terminated` | explicit measured boundary as zoned UTC or Unix seconds |
| `--run-id` | select a run while retaining its rental boundaries |

## `woof track`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof track inspect`

| argument | what it does |
|---|---|
| `FILE [FILE ...]` | track file (.csv, .tsv, .json, .parquet), or a directory of them |

| option | what it does |
|---|---|
| `--drop-when COL=VALUE` | drop rows whose COL equals VALUE (e.g. a receiver's no-fix flag); repeatable |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--height-col COL` | height column, metres (default: height) |
| `--height-datum {msl,agl}` | heights above mean sea level or above ground (default: msl) |
| `--height-fallback-col COL` | column used where the height is blank; repeatable, tried in order |
| `--json OUT` | directory to write <name>.json Track3D documents into (created if missing) |
| `--lat-col COL` | latitude column, degrees (default: lat) |
| `--lon-col COL` | longitude column, degrees (default: lon) |
| `--mapping FILE` | JSON or TOML column mapping with keys time, lat, lon, height, height_fallback, time_format, height_datum, drop_when |
| `--min-climb M` | climb above the starting ground, metres, that makes a launch (default: 300) |
| `--name NAME` | the track's name (default: the file stem); only with a single FILE |
| `--time-col COL` | time column (default: time) |
| `--time-format FMT` | a Python strptime format, or 'epoch' for Unix seconds (default: ISO 8601, date and time joined by a space or T); times without a zone are UTC |

## `woof track plan`

| argument | what it does |
|---|---|
| `PATHFILE [PATHFILE ...]` | path file (.csv, .tsv, .json, .parquet), or a directory of them |

| option | what it does |
|---|---|
| `--d02-window-km KM` | d02's side (default 72) |
| `--d03-spinup-h H` | d03's spin-up before launch, born from d02 (default 1) |
| `--d03-window-km KM` | d03's side (default 32.4) |
| `--drop-when COL=VALUE` | drop rows whose COL equals VALUE (e.g. a receiver's no-fix flag); repeatable |
| `--dx-km D1,D2,D3` | spacing of d01, d02, d03 in km (default 1.5,0.3,0.1) |
| `--dzbot M` | first layer depth in m for the band generator (default 10); lower it when a band packs levels finer than that near the ground |
| `--eta-band LO:HI:N[:msl\|agl]` | height band holding at least N levels; repeatable (default 0:2000:41:agl and 15000:25000:100, fitted under the model top) |
| `--eta-max-stretch R` | largest ratio between adjacent layer depths (default: the band generator's 1.08); raise it to pack many levels low and still reach the model top |
| `--eta-min-free-dz M` | thinnest layer in m the track-height bias may leave above 3 km AGL (default 50); the bias is weakened until the column meets it. 0 turns the floor off |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--gpu-mem-gib GIB\|auto` | the job's declared GPU memory (default auto: the estimate's upper bound) |
| `--height-col COL` | height column, metres (default: height) |
| `--height-datum {msl,agl}` | heights above mean sea level or above ground (default: msl) |
| `--height-fallback-col COL` | column used where the height is blank; repeatable, tried in order |
| `--history-s S` | d03 history interval during the flight (default 120) |
| `--hub-heights-m H1,H2,...` | heights above ground (m) for the in-model hub-wind diagnostic: interval max/min/mean wind at each, i.e. gusts by height (at most 32) |
| `--hub-site ID:LAT:LON` | a point sampled by the hub-wind diagnostic (e.g. a weather station); repeatable |
| `--icechunk-url URL` | the run's Icechunk repository, e.g. s3://BUCKET/PREFIX/{name}.icechunk ({name} is the run name; default {name}.icechunk beside the config) |
| `--inputs-prefix URL` | with --job-json: reference the config and companions as URLs under URL/<name>/ (push them with the printed woof go-job-push command) instead of carrying them inline |
| `--job-json` | also write a woof.go-job.v1 document per run into OUT/jobs/<tier>/ |
| `--lat-col COL` | latitude column, degrees (default: lat) |
| `--lon-col COL` | longitude column, degrees (default: lon) |
| `--mapping FILE` | JSON or TOML column mapping with keys time, lat, lon, height, height_fallback, time_format, height_datum, drop_when |
| `--margin-km KM` | ground d01 keeps around the track envelope (default 60; grown when d02 would not fit at the envelope's edge) |
| `--min-climb M` | climb above the starting ground, metres, that makes a launch (default: 300) |
| `--name NAME` | the run's name: [experiment] name, job id and Icechunk key (only with a single PATHFILE) |
| `--names-from {stem}` | name each run after its file stem, with characters a job id cannot carry replaced by '-' (needed for several PATHFILEs) |
| `--no-eta-bias` | do not bias the column toward the heights the track spends time at |
| `--out DIR` | directory the runs are written into |
| `--output-preset PRESET` | history preset (default auto: the lean track preset where this woof has one) |
| `--p-top-pa PA\|auto` | model top (default auto: the standard-atmosphere pressure 7 km above the track's peak, clipped to 300-5000) |
| `--physics auto\|explicit\|SUITE` | auto: the registered LES-nest tree suite, else explicit keys; explicit; or a tree suite id |
| `--relocation {auto,track,static}` | auto: d03 follows the track where this woof has the itinerary, else static nests; track: require it; static: never move |
| `--relocation-cadence-s S` | how often d03 may move (default 300) |
| `--result-prefix URL` | with --job-json: write each job's result JSON to URL/<name>.result.json |
| `--source SOURCE` | boundary source: auto (the track's suggestion where this woof can prepare it to the model top, else gfs), hrrr, ukv, gfs, era5, or any runnable registered source id |
| `--spinup-h H` | tree spin-up before launch, rounded out to the forcing cadence (default 3) |
| `--time-col COL` | time column (default: time) |
| `--time-format FMT` | a Python strptime format, or 'epoch' for Unix seconds (default: ISO 8601, date and time joined by a space or T); times without a zone are UTC |
| `--track-margin-cells N` | d03 cells the track keeps from d03's edges (default 40) |

## `woof track splice`

| option | what it does |
|---|---|
| `--blend-m M` | depth of a linear blend layer centred on each cutoff height (default 0: a hard switch) |
| `--child PATH` | two-grid form: the fine grid's wrfout files or run folder |
| `--child-domain N` | the child's domain number when a folder holds several |
| `--drop-when COL=VALUE` | drop rows whose COL equals VALUE (e.g. a receiver's no-fix flag); repeatable |
| `--edge-cells K` | cells at each lateral edge of every finer grid that are never used (its boundary rows and relaxation zone; default: the spec_bdy_width of a child.toml beside its history, else 5) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--fields-out DIR` | write each finer grid's merged frames into DIR/<grid>/ |
| `--group NAME` | the Icechunk group (default: splice/<name> for a path; spliced/<grid> for a field set) |
| `--height-col COL` | height column, metres (default: height) |
| `--height-datum {msl,agl}` | heights above mean sea level or above ground (default: msl) |
| `--height-fallback-col COL` | column used where the height is blank; repeatable, tried in order |
| `--icechunk URL` | also write into this Icechunk repository: a path sample as one (sample,) group, merged frames through the wrfout group writer, one group per grid |
| `--lat-col COL` | latitude column, degrees (default: lat) |
| `--lateral-blend-cells K` | cells, inside the edge zone, across which a finer grid fades in (default 3; 0 switches) |
| `--lon-col COL` | longitude column, degrees (default: lon) |
| `--mapping FILE` | JSON or TOML column mapping with keys time, lat, lon, height, height_fallback, time_format, height_datum, drop_when |
| `--min-climb M` | climb above the starting ground, metres, that makes a launch (default: 300) |
| `--name NAME` | the path's name (default: the file stem) |
| `--out FILE` | path sample output: .csv (one row per fix) or .json (rows plus the continuity statement) |
| `--parent PATH` | two-grid form: the coarse full-depth grid's wrfout files or run folder |
| `--parent-domain N` | the parent's domain number when a folder holds several |
| `--path FILE` | a 3-D path file (time, lat, lon, height), read with the `woof track inspect` column options |
| `--splice-height-m M` | two-grid form: the child's cutoff height (geopotential m) |
| `--tier PATH[,CUTOFF_M][,dN]` | one grid of the stack: its wrfout files' folder (or one file), its cutoff height in geopotential m (absent on the first, coarsest, full-depth grid) and its domain number when the folder holds several; repeat coarsest first |
| `--time-col COL` | time column (default: time) |
| `--time-format FMT` | a Python strptime format, or 'epoch' for Unix seconds (default: ISO 8601, date and time joined by a space or T); times without a zone are UTC |

## `woof update`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof var`

| option | what it does |
|---|---|
| `--4denvar` | 4DEnVar (WRFDA use_4denvar): with the FGAT slots, one ensemble per slot: --fgat-ep-dir per slot, or --ensemble-member files read at each slot's first guess time |
| `--4dvar` | 4D-Var over the --fgat-obs slots from --first-guess (the window's start): woof's forecast of the window (--namelist's physics, --boundary's tables) is the nonlinear trajectory and each slot's first guess (WRFDA's nl_d01 states); --max-ext-its reruns it from each loop's analysis (da_nl_model) |
| `--alpha-corr-scale` | horizontal localisation, km (WRFDA alpha_corr_scale; default 200) |
| `--alpha-hydrometeors` | WRFDA alpha_hydrometeors: the ensemble's cloud water, rain, ice, snow and graupel perturbations too (needs --cloud-cv-options 2 or 3 and members or ep files with all five) |
| `--alpha-std-dev` | WRFDA alpha_std_dev (default 1) |
| `--alpha-vertloc-opt {0,1,2}` | vertical localisation: 0 none, 1 --be-vertloc file, 2 log-p (default) |
| `--be` | WRFDA background-error file (be.dat, cv_options = 5); required except with --multi-inc 1 |
| `--be-vertloc` | WRFDA be.vertloc.dat (--alpha-vertloc-opt 1) |
| `--boundary` | the first guess's lateral boundary file (wrfbdy_d01, as WRFDA's 4D-Var reads it: real.exe's or woof's own WRF export); needed by the forecast, and rewritten into --var4d-lbc-out with --var4d-lbc |
| `--check-rh {0,1}` | WRFDA check_rh in the analysis transfer (0 or 1; default 0) |
| `--cloud-cv-options {0,2,3}` | WRFDA cloud_cv_options: 2 and 3 add cloud water, rain, ice, snow and graupel to the control variables, 2 with be.dat's statistics for them, 3 with WRFDA's fixed ones (0.001 kg/kg, one grid length); default 0 |
| `--cloud-len-scaling S[,S,S,S,S]` | with --cloud-cv-options: WRFDA len_scaling6-10, one value or five (qc,qr,qi,qs,qg) |
| `--cloud-var-scaling S[,S,S,S,S]` | with --cloud-cv-options: WRFDA var_scaling6-10, one value or five (qc,qr,qi,qs,qg) |
| `--dfi-cutoff-seconds` | WRF dfi_cutoff_seconds, Jc's filter cut-off period (default 3600) |
| `--dfi-nfilter {0,1,2,3,4,5,6,7}` | WRF dfi_nfilter, Jc's filter: 0 uniform, 1 Lanczos, 2 Hamming, 3 Blackman, 4 Kaiser, 5 Potter, 6 Dolph window, 7 Dolph (default); 8 (rhofil) is refused |
| `--ensdim-alpha` | members to read from --ep-dir (WRFDA ensdim_alpha) |
| `--ensemble-member` | a member's history file (wrfout) valid at the analysis time; repeat for each member (perturbations as WRFDA's gen_be_ep2) |
| `--ep-dir` | WRFDA ensemble perturbation files (u.e001 ... as gen_be_ep2 writes them) instead of members |
| `--ep-format {1,11}` | --ep-dir's ep_format (default 1) |
| `--eps` | gradient reduction target (WRFDA eps; default 0.01) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--fgat-ep-dir` | one time slot's ep directory (WRFDA's ep01, ep02, ...), in slot order, one per --fgat-obs (--4denvar, with --ensdim-alpha) |
| `--fgat-first-guess` | one time slot's first guess (fg01, fg02, ...), in slot order, one per --fgat-obs: the window's start, then evenly spaced, the last at its end. --first-guess stays the analysis-time background |
| `--fgat-lightning-obs` | one time slot's lightning file (ob01.lightning, ob02.lightning, ...), in slot order, one per --fgat-obs (FGAT and --4dvar) |
| `--fgat-obs` | one time slot's OBSPROC file (ob01.ascii, ob02.ascii, ...), in slot order; repeat for each slot (instead of --obs) |
| `--fgat-radar-obs` | one time slot's radar file (ob01.radar, ob02.radar, ...), in slot order, one per --fgat-obs |
| `--fgat-radiance-scene` | FGAT/--4dvar: an imager scene in the window; repeat for each (several per slot are fine). Each goes to the time slot its time falls in, as WRFDA bins radiances, and is compared with that slot's --fgat-first-guess; one outside the window is dropped |
| `--first-guess` | WRF first guess (wrfinput_d01 or a wrfout), WRFDA's fg |
| `--grid-id` | the bundle's grid name (default: the first guess's file name) |
| `--iau-window-s` | record an IAU window in the bundle (seconds); default: insert at once |
| `--increment` | also write analysis minus first guess (the bundle's increment.nc form, float64) to this path, for a cycle that applies it to a checkpoint |
| `--jcdfi-diag` | compute and report Jc ("Final value of Jc") without using it (WRFDA jcdfi_diag = 1 with jcdfi_use off; WRFDA's default, woof's opt-in) |
| `--jcdfi-penalty` | WRFDA jcdfi_penalty (default 10; the 4D-Var tutorial's namelist sets 1000) |
| `--jcdfi-use` | WRFDA jcdfi_use: the weak digital-filter constraint Jc (the TL state at the window's middle minus its DFI-filtered value) joins J and its gradient. With --tl identity every step's state is the start's, so Jc is ~0, as with WRFDA's enable_identity |
| `--je-factor` | WRFDA je_factor (required with an ensemble): Jb is weighted je/(je-1); <= 1 is full-ensemble mode (no static B) |
| `--landuse-table` | LANDUSE.TBL for the roughness (default: woof's packaged WRF table) |
| `--lightning-min-rh` | WRFDA lightning_min_rh, percent (default 85) |
| `--lightning-obs` | WRFDA's ob.lightning (flash rates as w, divergence and qv pseudo-observations; `woof var-lightning-obs` writes it from a flash list); 3D-Var |
| `--lightning-use` | the pseudo-observations to assimilate (WRFDA use_lightning_w/_div/_qv; default all three) |
| `--log` | also write the minimiser log to this file |
| `--max-ext-its` | outer loops (WRFDA max_ext_its; default 1) |
| `--max-vert-var-alpha` | percent of the localisation's variance kept (WRFDA max_vert_var_alpha; default 99) |
| `--min-flashrate` | WRFDA min_flashrate: reports below it make no w/div (default 2) |
| `--multi-inc {0,1,2}` | WRFDA multi_inc: 0 one resolution (default); 1 stage 1, write the innovations (gts_omb.NNN.<type>) to --omb-dir from the full-resolution first guess(es) and stop (no --be, no --out); 2 stage 2, minimise on the thinned first guess(es) with --omb-dir's innovations. 3D-Var, FGAT or --4dvar; one outer loop |
| `--namelist` | WRFDA's namelist.input (its &time_control, &domains, &physics, &dynamics, &bdy_control drive the forecast; the &wrfvar groups are ignored); needed by the forecast |
| `--nl-model {forecast,window}` | the nonlinear model: woof's forecast with the namelist's physics (forecast, default: WRFPLUS's wrf_run), or the TL window's own binary64 run with WRFPLUS's simplified physics (window; needs --tl window; runs WRFDA's adiabatic diff_opt 0 lane, which the forecast refuses) |
| `--no-orthonorm-gradient` | turn off WRFDA's orthonorm_gradient (on by default, as in the tutorial) |
| `--no-varbc` | radiances without bias correction |
| `--ntmax` | inner iterations per outer loop (WRFDA ntmax; default 50); a comma list gives each loop's |
| `--obs` | OBSPROC observations (ob.ascii); with FGAT give --fgat-obs per slot instead |
| `--omb-dir` | the gts_omb files' directory: written by --multi-inc 1, read by --multi-inc 2 |
| `--out` | analysis bundle directory to write (must not exist); required except with --multi-inc 1 |
| `--ph {analysis,balance}` | bundle PH: WRFDA's hydrostatic PH (analysis, default) or rebuilt by the bundle (balance) |
| `--radar-cloud-base {surface,level1}` | with rqv: the cloud base from the first guess's 2 m temperature and humidity (default; WRFDA cloudbase_calc_opt = 1) or from its lowest level (2) |
| `--radar-max-error-rv` | WRFDA max_error_rv: a radial velocity further than this many errors from the first guess is rejected (default 5) |
| `--radar-null-echo` | echo-free levels (-999.99 dBZ) pull a first guess above -15 dBZ down to it (rhv) and dry one of 20 dBZ or more above the cloud base (rqv) (WRFDA radar_non_precip_opt = 1); without it they are not used |
| `--radar-obs` | WRFDA's ob.radar (radial velocity and reflectivity super-observations); 3D-Var |
| `--radar-rhv-errors RAIN,SNOW,GRAUPEL` | errors of the retrieved mixing ratios, g/kg (WRFDA radar_rhv_err_opt = 2, its defaults 0.15,0.15,0.15); default: from the reflectivity's error, 0.5 to 1 g/kg |
| `--radar-rqv-heights LOWEST,HIGHEST` | with rqv: only echoes between these heights, m above sea level (WRFDA radar_rqv_h_lbound, radar_rqv_h_ubound; default all) |
| `--radar-saturated-dbz` | with rqv: the least reflectivity that means cloud (WRFDA radar_saturated_rf, default 25) |
| `--radar-use` | what to assimilate, a comma list: rv radial velocity (default), rhv rain, snow and graupel retrieved from reflectivity (WRFDA use_radar_rhv; needs --cloud-cv-options 2 or 3), rqv humidity where an echo above the cloud base means cloud (WRFDA use_radar_rqv) |
| `--radiance-bands` | imager bands in nm (default: the three WV bands and the 11.2 um window) |
| `--radiance-scene` | a cached imager scene directory (woof.obs.imager_scene: SatWeave, GOES ABI, AHI, SEVIRI); repeat for several (3D-Var; with FGAT or --4dvar use --fgat-radiance-scene) |
| `--rtm-emulator` | opt-in: a CRTM emulator artefact (woof.rtm.emulator; tools/crtm_emulator.py trains one) for CRTM's forward model and K-matrix; out-of-range columns fall back to CRTM. Not WRFDA: refused under GPUWM_WRF_EXACT=1 |
| `--rtm-emulator-backend {auto,torch,mlx,numpy,cupy}` | the emulator's runner (default auto: MLX on Metal, torch or CuPy on CUDA, NumPy on the host) |
| `--rtm-emulator-margin` | widen the emulator's trained input range by this fraction before falling back (default 0) |
| `--rtm-emulator-spot-fraction` | fraction of emulated columns re-run through CRTM each call, errors in the receipt (default 0.01; 0 turns the check off) |
| `--scheme KEY=VALUE` | a scheme generation selector for the forecast and window (mu_relax_generation=wrf_481, ...); repeat for several |
| `--thinning-km` | GSI thinning mesh (WRFDA thinning_mesh; default 60 km) |
| `--tier {auto,reference,oracle,production}` | auto (default): oracle on a CUDA device or Metal, otherwise reference (4D-Var, no device), with a one-line notice; reference: NumPy binary64; oracle: GPU binary64 with WRFDA's serial dot product (the reference's words); production: GPU binary32 |
| `--time-step` | WRF time_step in seconds (default: the first guess's DT) |
| `--time-window-max` | WRFDA time_window_max (default: the last --fgat-first-guess's time) |
| `--time-window-min` | WRFDA time_window_min, YYYY-MM-DD_hh:mm:ss (default: --first-guess's time); 4D-Var's analysis is at the window's start |
| `--tl {window,identity}` | the TL/AD model: P3a's binary64 window with WRFPLUS's simplified physics, linearised about the forecast (window, default: WRFDA's); or WRFPLUS's enable_identity (identity, FGAT-like). On Metal the run with the forecast reruns in a host-backend child process (CPU binary64) |
| `--trajectory {forecast,fgat}` | loop 1's slot first guesses: woof's forecast (default without --fgat-first-guess) or the --fgat-first-guess files (default with them); later loops always rerun the forecast |
| `--var4d-adaptive-step` | allow the namelist's use_adaptive_time_step: loop 1's forecast chooses the steps, and the later loops, the TL and the AD repeat them (woof's own: WRFDA has no reference for it) |
| `--var4d-bin` | WRFDA var4d_bin in seconds (default: the window over the slots); must divide the window and be divisible by the time step |
| `--var4d-hybrid-increment {add,wrfda}` | hybrid 4D-Var (--4dvar with --ensemble-member/--ep-dir): the analysis is the background plus the static and the ensemble increment (add, default: a correction), or plus the static increment only (wrfda: what WRFDA 4.7.1/4.8.1 write, da_solve.inc:1030-1033; the word-exact parity setting) |
| `--var4d-lbc` | WRFDA var4d_lbc: the boundary at the window's end in the control (needs --var4d-lbc-first-guess and --var4d-lbc-out) |
| `--var4d-lbc-end {total,last,wrfda}` | var4d_lbc's ana02: fg02 plus every loop's end increment (default), the last loop's, or none (fg02 itself, the ana02 WRFDA 4.7.1/4.8.1 writes) |
| `--var4d-lbc-first-guess` | var4d_lbc's first guess at the window's end (WRFDA's fg02) |
| `--var4d-lbc-out` | var4d_lbc: directory (must not exist) for wrfvar_output, ana02 (the end-of-window analysis) and, with --boundary, the updated wrfbdy_d01 (WRFDA's da_update_bc: the first record's tendency runs to ana02) |
| `--var4d-multi-interval` | allow a window past the boundary file's first interval (woof's own: WRFDA stops there) |
| `--var4d-ph {zero,hydrostatic}` | the TL start's g_ph: zero as WRFDA (default) or the opt-in hydrostatic g_ph |
| `--var4d-press {wrfda,dnw}` | da_transfer_xatowrftl's g_p integration: WRFDA's (default, word-exact) or the opt-in dnw correction |
| `--varbc-in` | WRFDA VARBC.in; default: a cold start for every sensor |
| `--varbc-out` | write the updated coefficients (VARBC.out) |
| `--window-minutes` | observation window half-width around the first guess's time (default 60; WRFDA's time_window_min/max) |
| `--work` | keep the forecast's prepared cases here (default: a temporary directory, removed) |
| `--wrfvar-output` | also write the analysis at the window's start as a WRF file (WRFDA's wrfvar_output) |

## `woof var-lightning-obs`

| option | what it does |
|---|---|
| `--aggregate` | sum over NxN-cell blocks (grid_flashes) |
| `--edge` | drop cells within this many points of the edges (default 3) |
| `--end` | window end, UTC, exclusive |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--first-guess` | the WRF first guess of the analysis (grid and level heights) |
| `--flash-product` | the product a CSV flash table comes from (LI-2-LFL files name themselves) |
| `--flashes` | flash file or glob (LI-2-LFL .nc, or CSV time,lat,lon); repeatable |
| `--min-confidence` | drop LI flashes whose flash_filter_confidence is below this |
| `--min-rate` | drop cells whose rate is not above this |
| `--out` | directory to write the file(s) into (created) |
| `--reference-area-km2` | flash rate per this area (default: the unit below; give both or neither) |
| `--reference-seconds` | flash rate per this time (default: the unit below) |
| `--rh-indicator` | every report's rh_indicator (qv = (2 rh_indicator + lightning_min_rh) % of saturation; -1: no qv) |
| `--slots` | 1 (default): ob.lightning for 3D-Var; N: ob01..obNN.lightning, one per FGAT/4D-Var slot |
| `--start` | window start, UTC (e.g. 2026-02-09T12:00Z) |
| `--unit-product` | whose flash rate unit to use: 'from-flashes' (default: the unit of the flashes' own product), 'wrfda' (WRFDA's 81 km2 per 1800 s), or a product key (mtg-li-lfl, glm); a product without a unit is refused |
| `--w-base` | w profile base, m (default 1000) |
| `--w-top` | w profile top, m (default 15000) |

## `woof var-radar-obs`

| option | what it does |
|---|---|
| `--cells` | block size, model columns a side (default 3; an odd size puts the report at its centre) |
| `--edge` | leave out this many columns at the edges (default 1) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--first-guess` | the WRF first guess of the analysis (the grid) |
| `--min-dbz` | a weaker mean is written as echo-free (default 0) |
| `--min-fraction` | the part of a block's cells a level needs (default 0.5) |
| `--mrms CACHE` | take reflectivity from MRMS, fetched into this directory (33 objects), not from --radar-grid |
| `--mrms-offline` | read --mrms's directory only |
| `--out` | the file to write (ob.radar, ob01.radar, ...) |
| `--radar-grid` | a gpuwm-obs.radar-grid file on the first guess's grid; repeatable |
| `--time` | the observations' time, UTC (e.g. 2026-05-20T21:00Z) |

## `woof verify`

| argument | what it does |
|---|---|
| `case` | benchmark or code-verification case to run and grade; or an observation scorer for a finished run: haze: smoke and haze AOD550 against AERONET Level 2 stations; ice: freezing rain and ice accretion against ASOS and mPING reports; sea-ice: sea-ice extent against the daily NOAA/NIC IMS analysis; sst: sea-surface temperature against OISST and NDBC buoys (woof verify KIND --help names its inputs) |

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--outdir OUT` | directory for the PNG and wrfout NetCDF output (omit to compute metrics only) |

## `woof verify-ensemble`

| option | what it does |
|---|---|
| `--baselines` | BASE.json: HRRR, RRFS, the REFS recipe or the archived HREF members beside it |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--keep-fields` | keep the members' fields on the lattice (work/fields) |
| `--members` | LIST.json: the ensemble's members (any engine, any run) |
| `--obs` | OBS.json: ASOS, soundings, buoys, MRMS, GLM |
| `--out` | writes scores.json, CSV tables and charts/ |

## `woof verify-exact`

| option | what it does |
|---|---|
| `--cases NAMES` | comma-separated case names |
| `--combos IDS` | comma-separated combo ids (default: every combo) |
| `--combos-file JSON` | combo list (default: RECORDINGS/provenance/sweep/combos.json) |
| `--default-arithmetic` | allow a run without GPUWM_WRF_EXACT=1 (not a 0 ULP proof) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--fixtures DIR` | per-scheme column fixtures (default: RECORDINGS/fixtures when present) |
| `--keep-history` | keep each replay's wrfout files (default: hash and delete) |
| `--list` | print the selection and exit |
| `--no-replay` | score fixtures only |
| `--out DIR` | where WOOF's replays and the results are written |
| `--raw-overlay DIR` | extra root holding reference raw arrays in the recording layout |
| `--recordings DIR` | recording root (runs.csv, inputs/, <build>/<case>/<combo>/) |
| `--referee {scalar,strict}` | the WRF build a PASS/FAIL is decided against (its Thompson-fixed variant where recorded); every recorded build is reported |
| `--repeat {auto,off}` | auto: run WOOF twice for combos whose checks ask for a repeat |
| `--run-summary CSV` | per-run-summary.csv with clean_reference (default: RECORDINGS/...) |
| `--score-only` | no card: rescore WOOF replays already stored under --out |
| `--shard I/N` | run every N-th selected run starting at the I-th (1-based) |
| `--strata LETTERS` | comma-separated strata (A, B, C, D, G, S...) |
| `--write-needs JSON` | list the referee raw arrays that would turn each digest miss into a ULP measurement (input to tools/verify_exact_raw_subset.py) |

## `woof verify-visuals`

`--station-source {auto,dynamical,iem}` picks the station-report archive: `dynamical` reads the Dynamical.org ASOS parquet archive (https://dynamical.org/catalog/asos-parquet/; the US and 14 other countries), `iem` the Iowa Environmental Mesonet ASOS service, and `auto` (the default) uses Dynamical where its station table lists a station inside the forecast domain and IEM otherwise, or when Dynamical fails.  `WOOF_VERIFY_STATION_SOURCE` sets the same choice for this command and for the finished-run background verifier; the flag wins over it.  Each archive keeps its own cache folder (`stations-dynamical/` and `stations/`), and `verification.json` and every `verification_HHMMSS.json` receipt name the archive used as `station_source`, with `station_source_reason` when auto fell back to IEM and `station_attribution` when Dynamical supplied the reports.  The background verifier never downloads: it reuses an existing decoded `surface.json` from the chosen archive.

| argument | what it does |
|---|---|
| `run_dir` | the run folder to score |

| option | what it does |
|---|---|
| `--append-to` | append station and radar rows to STATIONS.md and MRMS.md |
| `--cycle` | UTC cycle, YYYY-MM-DDTHH[:MM:SS]Z |
| `--domain N\|dNN` | on a run folder, score this domain only, by number or frame name (1 and d01 are the same; default: every domain); with packaged arms, the domain they belong to (default d01) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--field-arm LABEL=TEMPLATE` | NPZ path template, for example LABEL=fields/run-f{hour:02d}.npz |
| `--first-hour` | first forecast hour to score, counted from --cycle or, on a run folder without it, from the run's first frame (default: 1 for packaged arms, every finished hour of a run folder) |
| `--grid` | native lat/lon NPZ for archived field arrays |
| `--last-hour` | last forecast hour to score (default: 48 for packaged arms, every finished hour of a run folder) |
| `--list-pending` | print the durable verification state without fetching |
| `--manifest` | JSON list of native per-hour requests, or {hours: [...]} object |
| `--point-arm LABEL=DIR` | a packaged arm's point extracts, LABEL=DIR; repeatable |
| `--reference` | reference row in the native renderer table |
| `--reference-dir` | existing native reference files, named by its metadata table |
| `--refresh` | refetch observations and regenerate receipts |
| `--station-mode {observed,error}` | station dots show the observed value (default) or the forecast error |
| `--station-source {auto,dynamical,iem}` | station report archive: dynamical (Dynamical.org ASOS parquet), iem (Iowa Environmental Mesonet), or auto (default; WOOF_VERIFY_STATION_SOURCE overrides the default): Dynamical where it lists stations in the domain, otherwise IEM |
| `--station-table` | frozen station table used by point extracts |
| `--timeout` | seconds allowed for each public-source command |

## `woof version`

| option | what it does |
|---|---|
| `--check-pypi` | also ask pypi.org for the latest published version and say whether this install is behind, current or ahead of it. Off by default: `woof version` makes no network request unless this flag is given, and a lookup that does not answer prints nothing rather than an error |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--offline` | accepted for older scripts; names the default (no PyPI lookup) and changes nothing |
| `--pypi-timeout SECONDS` | seconds to wait for the index under --check-pypi (default 2.0) |

## `woof warm-kernels`

| option | what it does |
|---|---|
| `--all-profiles` | compile for every shipped physics profile |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--json` | print the report as one JSON document |
| `--levels` | vertical levels of the compile domain (default 40) |
| `--profile PROFILE` | a physics profile to compile for (repeatable); default: every profile a source defaults to |

## `woof windfarm`

| option | what it does |
|---|---|
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |

## `woof windfarm layout`

| argument | what it does |
|---|---|
| `CONFIG` | experiment TOML whose domain the turbines are placed on |
| `TURBINES` | turbine table: .csv, GeoJSON FeatureCollection of points, or a sites.v1 JSON |

| option | what it does |
|---|---|
| `--curve ID` | turbine-library curve for every turbine whose row names none (required for a sites.v1 document) |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--grid-id N` | domain to place the turbines on (default: 1) |
| `--json` | print the summary as one JSON document instead of a table |
| `--library FILE` | turbine library JSON (default: the bundled woof/data/energy/turbine_library.json) |

## `woof windfarm standard`

| argument | what it does |
|---|---|
| `TURBINES` | turbine CSV: name, lat, lon, hub_height_m, rotor_diameter_m, turbine_type [, rated_kw] |

| option | what it does |
|---|---|
| `--card` | GPU to size for, passed to woof domain |
| `--cycle YYYY-MM-DDTHH\|latest` | forcing cycle, passed to woof domain |
| `--hours` | forecast length in hours (default 48) |
| `--out TOML` | forecast TOML to write; the turbine lists go to farm/ beside it |
| `--scheme {mav,fitch_wrf,off}` | wake scheme on the farm nest (default mav) |
| `--source` | forcing source (hrrr, gfs, ecmwf-open-data, ...) |
| `--tke-factor` | windfarm_tke_factor (default 0.25, WRF's) |
| `--variant {cheap,heavy,standard}` | nest ladder and column: standard 12-3-1 km x 70 levels (default), cheap 12-3 x 49, heavy 12-3-1-0.5 x 80 |
| `--vram-gib` | VRAM budget, passed to woof domain |

## `woof-carried-channel`

Takes no options of its own.

## `woof-carried-channel candidate`

| option | what it does |
|---|---|
| `--carried` | the root of the carried package |
| `--classified` | the classification receipt that classify wrote |
| `--expected-release-id` | independent trusted id, not an id copied from received JSON |
| `--manifest` | the release manifest that emit wrote |
| `--out` | new output path; otherwise allocate a new owned generation |
| `--receiver` | the trusted local receiver tool |

## `woof-carried-channel classify`

| option | what it does |
|---|---|
| `--decisions` | the authored classification decisions JSON |
| `--expected-review-id` | the review id, chosen independently of the review file |
| `--out` | new output path; otherwise allocate a new owned generation |
| `--receiver` | the trusted local receiver tool |
| `--review` | the review that the review command wrote |

## `woof-carried-channel emit`

| option | what it does |
|---|---|
| `--new` | the Git revision of the new snapshot |
| `--new-version` | the release version the new snapshot is |
| `--old` | the Git revision of the old snapshot |
| `--old-repo` | read the old endpoint from a separate public mirror |
| `--old-version` | the release version the old snapshot is |
| `--out` | new output path; otherwise allocate a new owned generation |
| `--repo` | the Git repository holding the new snapshot |
| `--scope` | the scope JSON that the scope command wrote |

## `woof-carried-channel feedback`

| option | what it does |
|---|---|
| `--carried` | the root of the carried package |
| `--classified` | the classification receipt that classify wrote |
| `--evidence` | a reference to behavioural evidence for the offer; repeatable |
| `--expected-release-id` | independent trusted id, not an id copied from received JSON |
| `--include-source` | explicit selected carried path whose whole bytes may be exported |
| `--index` | a candidate row to offer, by index; repeatable |
| `--manifest` | the release manifest that emit wrote |
| `--out` | new output path; otherwise allocate a new owned generation |
| `--receiver` | the trusted local receiver tool |

## `woof-carried-channel review`

| option | what it does |
|---|---|
| `--bootstrap` | no inherited classifications |
| `--carried` | the root of the carried package |
| `--expected-release-id` | independent trusted id, not an id copied from received JSON |
| `--manifest` | the release manifest that emit wrote |
| `--out` | new output path; otherwise allocate a new owned generation |
| `--previous` | the previous review, whose classifications carry over |
| `--receiver` | the trusted local receiver tool |

## `woof-carried-channel scope`

| option | what it does |
|---|---|
| `--out` | new output path; otherwise allocate a new owned generation |
| `--receiver` | the trusted local receiver tool whose mapping is exported |

## `woof-carried-channel verify-feedback`

| option | what it does |
|---|---|
| `--carried` | the root of the carried package, to recompute the pair identities |
| `--classified` | the classification receipt, to check the feedback's link to it |
| `--expected-feedback-id` | the feedback id, chosen independently of the feedback file |
| `--expected-release-id` | independent trusted id, not an id copied from received JSON |
| `--feedback` | the feedback document to verify |
| `--manifest` | the release manifest that emit wrote |
| `--receiver` | the trusted local receiver tool |
| `--require-pairs` | fail unless every pair identity was recomputed from the carried files |

## `woof-carried-channel verify-git`

| option | what it does |
|---|---|
| `--manifest` | the release manifest that emit wrote |
| `--old-repo` | a separate repository holding the old snapshot (default: --repo) |
| `--repo` | the Git repository holding the new snapshot |

## `woof-mapped-inspect`

| option | what it does |
|---|---|
| `--grib1-bridge` | decode GRIB1 with this bridge executable (selects the Python engine) |
| `--grib2-dump` | decode GRIB2 records with this grib2_dump executable (selects the Python engine) |
| `--grib2-inventory` | list GRIB2 records with this grib2_inventory executable (selects the Python engine) |
| `--input` | a source file to decode; repeat for each file |
| `--input-manifest` | a manifest that binds the input files by hash; give it with --input-manifest-sha256 |
| `--input-manifest-sha256` | the expected SHA-256 of the input manifest |
| `--mapping` | the rw-wps.mapping.v1 source mapping to decode with |

## `woof-member-prep`

| option | what it does |
|---|---|
| `--cycle YYYY-MM-DDTHH` | the model cycle whose member is staged, in UTC; it selects the declared upstream-relative paths under --inputs and is recorded in the staging receipt |
| `--describe SET` | print one packaged member set's declared members, statistics and products, then exit |
| `--grib2-inventory` | override the resolved inventory executable |
| `--inputs ROOT` | root holding fetched files at their declared upstream-relative paths |
| `--list-member-sets` | print the packaged member sets and exit |
| `--member ID` | declared member id |
| `--member-set SET` | packaged member-set id (see --list-member-sets) |
| `--members-document JSON` | explicit rw-wps.members.v1 document instead of a packaged set (its SHA-256 is recorded in the receipt) |
| `--output ROOT` | root the member-addressed prepared tree is written under |
| `--products P,P` | comma-separated declared products (default: all declared) |
| `--steps H,H,...` | forecast hours to prepare, e.g. 0,3,6 |
| `--verify-only FILE` | verify one file's bytes against --member and print the evidence; nothing is staged |

## `woof-prepared-forecast`

`--tiles JSON` is the only way to stream this route: its hash-bound experiment cannot carry a `[tiles]` table, so the table rides on the flag.  `--render-products` (with `--render-dir`) is render-on-first-committed-frame, off by absence.  `--materialize-authorities` and `--show-capabilities` each select a DIFFERENT program with its own options and must be the first argument on the line.

| option | what it does |
|---|---|
| `--ack` | registry-owned expert acknowledgement id; repeat as needed. The hash-bound experiment's acknowledgements array delivers the same consent |
| `--arwen-plus` | EXPERIMENTAL: WOOF-ArWen+, the fused fast paths, on every domain whose configuration they hold; a run they hold no part of is refused by name before anything is fetched (docs/arwen-plus.md). The same as ARWEN_PLUS=1 |
| `--branch-config TOML` | a woof branch copy of --experiment-config: the settings a restart may change (run length, history cadence, [output], [relocation], [tiles]) are taken from it; every other setting must equal the bound config's |
| `--devices N` | resident slab count; replaces [devices] count |
| `--devices-table JSON` | _(accepted, but not listed by --help)_ |
| `--domain-bundle` | explicit hierarchy d01 bundle; if omitted it is derived from the hash-bound domain-artifacts manifest |
| `--edge-hold KM` | Root hydrometeor envelope in km. Zero keeps the linear table. |
| `--experiment-config` | the experiment configuration the domain was prepared from |
| `--frame-markers` | publish OUTDIR/ready/<frame>.json after each history frame is fsynced, self-validated and renamed into place (the default). A marker that exists names a frame that is complete and readable, which is the signal to poll for instead of racing the writer with a size check |
| `--health-check {lagged,strict}` | How the per-step health gate reads its result: 'lagged' (default; checked one step later, always before history, checkpoints and the end of the run) or 'strict' (read back every step). WOOF_HEALTH_CHECK sets the same; --health-debug forces strict. |
| `--health-debug` | Validate the canonical whole-domain state each step. |
| `--history-interval-seconds` | history cadence; must equal the hash-bound experiment's d01 history_interval_s, and defaults to it when omitted |
| `--hosts HOST:CARDS,...` | EXPERIMENTAL: run the split's ranks on several machines, e.g. hostA:0-7,hostB:0-7 (one rank per card listed; the first host is this one; the others are started over ssh with the same command and the same paths); replaces [devices] count and ids |
| `--io-mode {history}` | history, the one mode: write history files |
| `--keep-checkpoints N` | how many complete checkpoint sets the run keeps in its folder (default 1, enough to resume); 0 keeps every set, which a later branch or downscale from an earlier hour needs. Without it WOOF_KEEP_CHECKPOINTS decides when it is set |
| `--materialize-authorities` | create one hash-receipted named-source experiment/WPS authority pair for an exact physics profile, then exit. Run it first on the line and with --help after it for that mode's own options |
| `--no-frame-markers` | do not publish frame-ready markers |
| `--no-memory-gate` | restore a forecast whose priced peak envelope exceeds this card's free memory anyway, as `woof go --no-memory-gate` does: the envelope is an upper bound and the card's own allocation then decides; a model state too big to build at all is still refused |
| `--outdir` | folder for the run's output |
| `--physics-profile` | optional assertion that the hash-bound experiment IS this shipped suite, refused on any switch drift; omitted, the experiment's own physics runs as written and its WRF-verification status is reported, never gating |
| `--prepared-content-sha256` | the SHA-256 of the sealed preparation's content; with --proof-sha256, binds a finished preparation |
| `--prepared-head-sha256` | head_sha256 of boundary-stream/head.json: binds a chained preparation at its head, so the forecast starts while the later boundary intervals are still being prepared; the proof and cache digests are checked at the seal |
| `--prepared-root` | the prepared domain to run |
| `--progress-every N` | report every Nth model step (default 1, WRF's own cadence). The first and last step of every domain are always reported, and this thins ONLY `step` records -- output, restart and domain events are never thinned |
| `--progress-format {text,jsonl,off}` | how this run reports its progress. `text` (the default) prints one WRF-shaped `Timing for main:` line per model time step per domain on stdout and ALSO writes the machine stream to OUTDIR/progress.jsonl; `jsonl` writes only that stream, leaving stdout free of sentences; `off` disables per-step reporting entirely |
| `--progress-output PATH` | where the machine stream is written; defaults to OUTDIR/progress.jsonl. Append-only JSONL at gpuwm.step-log/v3 (gpuwm.step-log/v4 when the run carries an adaptive time step, which adds `dt` to every step record), one record per printed line, with a dense `sequence` so a consumer can detect a lost line. `-` sends the records to stdout instead of to a file, which with --progress-format jsonl is a pure record pipe |
| `--proof-sha256` | sha256 of the sealed preparation's proof.json; with --prepared-content-sha256, binds a finished preparation |
| `--publish-cmd COMMAND` | optional delivery command; manifest JSON on stdin, no shell (default: off) |
| `--publish-root DIR` | local static web root (default: run output/www) |
| `--radar-heating-table JSON` | [radar_heating] as JSON: radar latent heating windows for the first active_minutes of the run, without editing a prepared configuration |
| `--render-dir DIR` | where --render-products publishes; defaults to OUTDIR/png. Ignored without --render-products |
| `--render-products SPEC` | `woof render --products`' own spec -- a comma-separated product list, or `all`, or `none` -- for every frame this run commits, each drawn on a worker thread as it lands while the forecast is still integrating, one render at a time. Absent is off, and off is the default: there is deliberately no second switch, so "which products" has one answer that cannot disagree with itself. The first frame is the analysis at t = 0, durable before a single step is integrated |
| `--render-section lat,lon,lat,lon\|FILE.json` | `woof render --section`'s own value: the line every xsec: product in --render-products is cut along. Ignored without --render-products |
| `--restart` | Resume a canonical checkpoint with this exact sealed preparation/configuration. |
| `--run-seconds` | forecast length the model integrates; defaults to the hash-bound experiment's run_seconds when omitted. A shorter length runs the first part of the prepared forecast from the same prepared state; a length past the prepared boundary forcing refuses naming the last prepared lead |
| `--show-capabilities` | print this runner's capability JSON and exit; it must be the only argument |
| `--simulated-radar-table JSON` | [simulated_radar] options as JSON; overrides output options without editing a prepared configuration |
| `--source {20crv3,20crv3-cf,aifs,aigefs,aigfs,earth2,earth2-aida,earth2-aifs,earth2-aifs-ens,earth2-aifs2,earth2-aifs2-ens,earth2-atlas,earth2-atlas-crps,earth2-atlas-si,earth2-aurora,earth2-aurora15,earth2-aurora15-6h,earth2-aurora15-ensemble,earth2-aurora15-ensemble-6h,earth2-fcn3,earth2-fengwu,earth2-fuxi,earth2-gencast-mini,earth2-graphcast-operational,earth2-graphcast-small,earth2-healda-v2,earth2-pangu,earth2-sfno,earth2-stormcast,earth2-stormcast-conus,earth2-ucast,earth2-weathernext-cyclones,earth2-weathernext-cyclones-mini,earth2-weathernext2,earth2-weathernext2-mini,earth2-weathernext2-model2,earth2-weathernext2-model3,earth2-weathernext2-model4,ecmwf-ens,ecmwf-open-data,ecmwf-open-data-0p1,era5,era5-l137,gdas,gefs,gefs-reforecast,gefs-reforecast-weekly,gefs-v11,gefs-v11-flat,gem-gdps,gem-hrdps,gem-rdps,gfs,gfs-pressure,hafs-a,hafs-b,hex-global,hrrr,hrrr-ak,hrrr-native,hrrr-prs,icon-d2,icon-eu,icon-global,icon-global-ml,mapped,met-office-global,nam,nam218,narr,rap,rap-native,rap-native-na,rap13,rrfs,rrfs-ens,rrfs-ens-ak,rrfs-ens-hi,rrfs-ens-pr,rrfs-public,ukv}` | the source the domain was prepared from |
| `--source-manifest-sha256` | sha256 of the preparation's portable source manifest; required, except with --prepared-head-sha256 naming an as-posted head, which binds its input plan instead (its seal writes the manifest, held to that plan) |
| `--stream-init {auto,resident,store}` | which road a STREAMED forecast builds its domain on. `resident` restores the prepared cache into one full-domain DomainState, attaches physics to it and lets the streaming seam copy it into the pinned host store -- the road with the parity proof, and the one that caps the domain at the size of the CARD rather than of the machine (MEASURED at nz = 49: the prepared case costs about 15 780 B/column, so 1024x1024 is refused on a 16 GB card while the streamed forecast it would have fed needs about 6 GiB). `store` fills the same store one ROW SLAB at a time and never allocates a domain-shaped device array, so the ceiling is the machine's pinned RAM. `auto`, the default, prices the resident state from the cache's own state/* manifest times the measured physics headroom and takes the resident road wherever it fits inside 0.80 of the card's free memory. Meaningful only when the run streams: with [tiles] off the resident state IS the domain and this flag changes nothing |
| `--tiles JSON` | the [tiles] table this forecast integrates under, as a JSON object with the keys woof.core.streaming.StreamingOptions takes (mode/tile_nx/tile_ny/nbuffers/halo/store/write_mode/pipeline/vram_budget_bytes/host_budget_bytes). For the caller whose hash-bound experiment cannot carry one: the native HRRR chain hands this runner the authority its preparer BUILT, which has no [tiles] table, so a user's block had nowhere to ride. Validated by the same StreamingOptions.from_mapping the config front door uses, and binds no identity -- omitted, the hash-bound experiment's own table (usually none) runs |
| `--wps-namelist` | the WPS namelist the domain was prepared from |

## `woof-prepared-forecast --materialize-authorities`

| option | what it does |
|---|---|
| `--base-experiment-config` | the experiment configuration to start from |
| `--base-wps-namelist` | the WPS namelist to start from |
| `--explain` | print the full reasoning, alternate routes and per-item evidence behind this command's output, instead of the default one-line-per-item summary |
| `--output-directory` | folder for the published experiment and WPS pair and their receipt |
| `--physics-profile` | shipped suite to materialize into the experiment; omitted, the base config's own physics is published unchanged and its WRF-verification status is reported |
| `--source {20crv3,20crv3-cf,aifs,aigefs,aigfs,earth2,earth2-aida,earth2-aifs,earth2-aifs-ens,earth2-aifs2,earth2-aifs2-ens,earth2-atlas,earth2-atlas-crps,earth2-atlas-si,earth2-aurora,earth2-aurora15,earth2-aurora15-6h,earth2-aurora15-ensemble,earth2-aurora15-ensemble-6h,earth2-fcn3,earth2-fengwu,earth2-fuxi,earth2-gencast-mini,earth2-graphcast-operational,earth2-graphcast-small,earth2-healda-v2,earth2-pangu,earth2-sfno,earth2-stormcast,earth2-stormcast-conus,earth2-ucast,earth2-weathernext-cyclones,earth2-weathernext-cyclones-mini,earth2-weathernext2,earth2-weathernext2-mini,earth2-weathernext2-model2,earth2-weathernext2-model3,earth2-weathernext2-model4,ecmwf-ens,ecmwf-open-data,ecmwf-open-data-0p1,era5,era5-l137,gdas,gefs,gefs-reforecast,gefs-reforecast-weekly,gefs-v11,gefs-v11-flat,gem-gdps,gem-hrdps,gem-rdps,gfs,gfs-pressure,hafs-a,hafs-b,hex-global,hrrr,hrrr-ak,hrrr-native,hrrr-prs,icon-d2,icon-eu,icon-global,icon-global-ml,mapped,met-office-global,nam,nam218,narr,rap,rap-native,rap-native-na,rap13,rrfs,rrfs-ens,rrfs-ens-ak,rrfs-ens-hi,rrfs-ens-pr,rrfs-public,ukv}` | the source the experiment is published for |

## `woof-prepared-tree-forecast`

`--sealed-forcing-extension` selects the append-only forcing-prefix checkpoint contract.

| option | what it does |
|---|---|
| `--arwen-plus` | EXPERIMENTAL: WOOF-ArWen+, the fused fast paths, on every domain whose configuration they hold; a run they hold no part of is refused by name before anything is fetched (docs/arwen-plus.md). The same as ARWEN_PLUS=1 |
| `--branch-config TOML` | a woof branch copy of --experiment-config: the settings a restart may change (run length, history cadence, [output], [relocation], [tiles]) are taken from it; every other setting must equal the bound config's |
| `--devices N` | split every grid the tree's [devices] domains names (default every grid) into N resident slabs; replaces [devices] count |
| `--devices-table JSON` | the tree's [devices] table as JSON (count, grid, ids, transport, domains); validated here, without modifying the prepared configuration or its digests |
| `--edge-hold KM` | Specified root hydrometeor envelope in km. Zero keeps the linear table. |
| `--experiment-config` | the experiment configuration the tree was prepared from |
| `--experiment-config-sha256` | the SHA-256 that experiment configuration must have |
| `--frame-markers` | publish OUTDIR/ready/<frame>.json after each history frame is fsynced, self-validated and renamed into place (the default). A marker that exists names a frame that is complete and readable, which is the signal to poll for instead of racing the writer with a size check |
| `--health-check {lagged,strict}` | How the per-step health gate reads its result: 'lagged' (default; checked one step later, always before history, checkpoints and the end of the run) or 'strict' (read back every step). WOOF_HEALTH_CHECK sets the same; --health-debug forces strict. |
| `--health-debug` | validate the whole model state at every step |
| `--io-mode {history,none}` | history (default) writes history files; none writes none |
| `--keep-checkpoints N` | how many complete checkpoint sets the run keeps in its folder (default 1, enough to resume); 0 keeps every set, which a later branch or downscale from an earlier hour needs. Without it WOOF_KEEP_CHECKPOINTS decides when it is set |
| `--no-frame-markers` | do not publish frame-ready markers |
| `--no-memory-gate` | restore a tree whose priced peak envelope exceeds this card's free memory anyway, as `woof go --no-memory-gate` does: the envelope is an upper bound and the card's own allocation then decides; a model state too big to build at all is still refused |
| `--outdir` | folder for the run's output |
| `--physics-profile ID` | assert every hash-bound domain uses the named suite; omit to preserve mixed per-domain physics |
| `--preparation-receipt-sha256` | sha256 of the sealed tree's preparation document (proof.json or receipt.json) |
| `--prepared-head-sha256` | head_sha256 of boundary-stream/head.json: binds a chained tree's preparation at its head, so the forecast starts while the root's later boundary intervals are prepared; the seal is bound at the end |
| `--prepared-root` | the sealed prepared domain tree to run |
| `--progress-every N` | report every Nth model step (default 1, WRF's own cadence). The first and last step of every domain are always reported, and this thins ONLY `step` records -- output, restart and domain events are never thinned |
| `--progress-format {text,jsonl,off}` | how this run reports its progress. `text` (the default) prints one WRF-shaped `Timing for main:` line per model time step per domain on stdout and ALSO writes the machine stream to OUTDIR/progress.jsonl; `jsonl` writes only that stream, leaving stdout free of sentences; `off` disables per-step reporting entirely |
| `--progress-output PATH` | where the machine stream is written; defaults to OUTDIR/progress.jsonl. Append-only JSONL at gpuwm.step-log/v3 (gpuwm.step-log/v4 when the run carries an adaptive time step, which adds `dt` to every step record), one record per printed line, with a dense `sequence` so a consumer can detect a lost line. `-` sends the records to stdout instead of to a file, which with --progress-format jsonl is a pure record pipe |
| `--publish-cmd COMMAND` | optional delivery command; manifest JSON on stdin, no shell (default: off) |
| `--publish-root DIR` | local static web root (default: run output/www) |
| `--radar-heating-table JSON` | [radar_heating] as JSON: radar latent heating windows for the first active_minutes of the run, without editing a prepared configuration |
| `--render-dir DIR` | picture directory (default OUTDIR/png); ignored without --render-products |
| `--render-products SPEC` | plot selectors for every committed frame of every grid, each drawn as it lands, 'all', or 'none'; omitted means no rendering |
| `--render-section lat,lon,lat,lon\|FILE.json` | the line every xsec: product is cut along, `woof render --section`'s own value; ignored without --render-products |
| `--restart` | resume from any member of a gpuwmrst checkpoint set written by an earlier run of this prepared tree. The forecast length (run_seconds), the output/restart cadence (history_interval_s, restart_interval_s) and each domain's history window (history_begin_s, history_end_s) may differ from the run that wrote it -- the same contract `woof run --restart` publishes. Under an adaptive clock the controller's targets and clamps (target_cfl, target_hcfl, the time-step bounds, max_step_increase_pct, the substep floor min_time_step_sound) may differ too: they govern future steps rather than model state, and a resume that retunes them is reported rather than refused, so a dead run can be recovered with the setting that would have saved it. Turning use_adaptive_time_step itself on or off is still refused, as is anything else |
| `--sealed-forcing-extension` | write/restore checkpoints using the explicit append-only forcing-prefix contract |
| `--show-capabilities` | print this runner's capability JSON and exit; it must be the only argument |
| `--simulated-radar-table JSON` | [simulated_radar] options as JSON; overrides output options without editing a prepared configuration |

## `woof-wrf-runtime-check`

| option | what it does |
|---|---|
| `--bridge-dir` | the folder of the runtime bundle's Rust bridges to verify |
| `--contract` | print the distribution contract and verify nothing |
| `--receipt` | also write the verification result to this JSON file |
| `--skip-gpu` | verify without a CUDA card (the Windows runtime is CPU-only) |

## `woof-wrf-init`

The same program as `rw-wps`, under its other installed name; every option above applies.
