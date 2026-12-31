# Configuration knobs (WRF namelist parity)

**Two ways in, both first-class.** Write the experiment TOML yourself --
`[shared]` and `[[domain]]` take the WRF namelist keys verbatim, same
spelling, same meaning, per-domain where WRF is per-domain -- or hand
`woof import-namelist WPS INPUT` a WRF `namelist.wps` +
`namelist.input` pair and it writes one for you. A shipped physics
profile is a third and shorter road to the same loader: a name for
switches you could have typed, never a gate on what you may write
([PHYSICS.md](PHYSICS.md)). Every setting and its default: [SETTINGS.md](SETTINGS.md).

WOOF-ArWen's configuration surface is the experiment TOML
(`[experiment]` / `[projection]` / `[shared]` / `[[domain]]` /
`[case_data]` / `[perturbation]` / `[tiles]` / `[output]`), and the
import contract is *never silent*: every namelist key lands in exactly
one of three report sections --

- **translated** -- a TOML value came out of it (including the one
  ratified physics substitution, RRTMG to RTE+RRTMGP);
- **fixed by WOOF-ArWen** -- WRF has options there, WOOF-ArWen implements exactly
  one value; the key is validated against that value (anything else is
  a hard error) and the report records the pin and why;
- **not implemented** -- consumed without a counterpart, each with a
  reason.

A setting that changes the forecast maps onto an implemented equivalent or
is refused with the breakage named ("What a WRF namelist setting becomes",
at the end of this page). Machinery WOOF does not run (`&logging`,
the operational fork's `gsd_diagnostics` and history-cadence
switch, `prec_acc_dt`, real.exe vertical-interpolation choices)
is inert while its selector is off. Digital filter initialization is
implemented on the GPU with Rust coefficient and output paths, for
every `dfi_opt`; see
[DFI startup](PHYSICS.md#digital-filter-initialization). Filter 8 is opt-in:
"native WRF 4.7.1 fails here; this fixes it, not bitwise to WRF".
The other machinery is reported under "Physics substitutions", limited to
the initial placement or the output files.

This page is the complete knob table. "Default" is the value a key
takes when omitted from the TOML (the frozen `RunConfig` default,
`woof/config.py`); where WRF's Registry default differs, the importer
emits the WRF value explicitly so an imported experiment resolves the
way WRF would. Physics *selection* values and their maturity labels
live in [PHYSICS.md](PHYSICS.md); this page covers the knobs around
them.

A file for real data (one with a `[fetch]` or `[case_data]` table) does not
fall back to those idealised defaults for its physics. A scheme family it
names nothing for -- microphysics, radiation, surface layer, land surface,
boundary layer, cumulus -- takes what `woof domain` would write for that
source and grid spacing, and one line lists what was filled. A file that
names no physics at all takes that whole suite. Write `0` to turn a family
off. A file whose schemes are those of a suite also takes that suite's own
switches where it leaves them out, and one line lists them: with the HRRR
suite's schemes, for example, the aerosol optics, the sun-angle albedo, the
monthly albedo and leaf area and the land mix of each cell. A key you write
keeps its value. A file translated from a WRF namelist keeps WRF's values;
one that 3.0.19 or an earlier release translated does not carry them, so
translate the namelist again. An option that only a scheme you did not choose reads (`dust_opt`
without `chem_sets`, `dveg` without Noah-MP) changes nothing, and one line
names it.

**Matching names does not match the whole WRF configuration.** The defaults for
`emdiv`, `hypsometric_opt` and `h_sca_adv_order` differ from WRF's
Registry defaults, as the rows below state. `moist_cq` now defaults to `true`;
explicit `false` omits the moist correction and is a comparison counterfactual.
A TOML file that relies on differing defaults is outside a WRF comparison unless
that exact configuration was measured. The published WRF validation record does
not transfer to an untested configuration. Importing a namelist makes the mapped
values and declared substitutions explicit; it does not itself establish
statistical equivalence or forecast accuracy.

## `[output]` -- which variables the wrfout files carry

WRF's `iofields_filename`, as a selection over the inventory the run
already produces; an imported namelist that names such a file gets this
table written from it. `preset = "standard"` (the default) leaves out eleven
scheme internals WRF also keeps out of its history; `"full"` writes everything;
`"minimal"` and `"severe"` are named sets; `history_vars` /
`history_drop` are explicit include and exclude lists, mutually
exclusive. The same table sits inline on a `[[domain]]` as
`output = { ... }` and overrides the tree-wide one for that domain, as
`[tiles]` does. It changes no number the model computes and does not
enter the restart identity, so a trimmed run resumes a full run's
checkpoints. Full page:
[OUTPUT-VARIABLES.md](OUTPUT-VARIABLES.md).

## GRIB2 output

`woof export-grib2 RUN_DIR --out EXPORT_DIR --zip` turns saved history
into `wrfsfc_dNN_<valid>.grib2` and `wrfprs_dNN_<valid>.grib2` per domain
and time, plus `manifest.json`. Every product comes from the WOOF
post-processor (catalog `woof-post/v1`), computed on a GPU when one has room
and on the CPU otherwise; both give the same bytes. `--post-device gpu|cpu`
forces a device. `--domains`, `--times`, `--start`, `--end`, `--fields`
and `--levels` choose what is written, `--packing simple` replaces the
default complex packing, and `--winds earth` rotates wind components to
east/north. [GRIB2 export](../grib2-export.md) lists the fields.

In a run-plan document `run_options.grib2 = true` exports each history
frame while the forecast runs (off by default); `woof go CONFIG.toml
--grib2` sets the same option. Files land in `<run>/grib2/` and
`<run>/grib2-grib2.zip` follows when the forecast ends. A restarted
forecast exports into its own attempt folder. `woof render HISTORY...
--grib2-out EXPORT_DIR` exports the frames a render draws.

## `[case_data]` -- the inputs a config-driven run declares

`woof run CONFIG.toml` is the config-driven route, and `[case_data]` is
where that config names the data it runs on. Every input path and every
policy is **declared, never implicit**: the loader
(`woof/case_data.py`) refuses an unknown key and refuses a missing
required one, listing all of them at once rather than the first it
reached.

`woof domain` and `woof import-namelist` write this table for you. The
table below is for hand-authoring it, and for reading what the wizard
wrote.

**Required -- the run is refused without them.**

| key | what it names |
|---|---|
| `forcing` | the meteorological input: one path, a list of paths, or a glob. A glob that matches nothing is refused, except under `woof static`, which never opens it. |
| `vtable` | the WPS Vtable selector authority for `forcing`. Also unread by `woof static`. |
| `wps_namelist` | the `namelist.wps` whose geometry the domains are built on. |
| `geog_root` | the WPS_GEOG static geography tree ([DATA.md](DATA.md)). |
| `sfcp_to_sfcp` | real-init surface-pressure policy: a knob, and `false` is a legitimate answer, so it is declared rather than defaulted. |
| `output_title` | the `TITLE` global attribute written into every wrfout this config produces. It is required because it is provenance: a history file that cannot say which experiment wrote it is not reproducible, and there is no sensible default for the name of your own run. |

**Optional.**

| key | what it names |
|---|---|
| `forcing_interval_s` | forcing cadence, when it should not be discovered from the files. |
| `output_domain` | which domain's history the run publishes. |
| `source_orography` | a NetCDF file supplying source orography; without it the forcing catalog's invariant geopotential is used. |
| `source_orography_variable` | the variable to read out of `source_orography`. |
| `co2_vmr` | Positive COâ‚‚ mole fraction consumed by the selected classic RRTM, legacy RRTMG or RRTMGP absorption; e.g. `0.000420` for 420 ppm. Off, analytic and Dudhia-only radiation retain it as inactive input authority. |
| `water_temperature_overlay` | a water-temperature overlay file ([water-temperature-overlay](../water-temperature-overlay.md)). |
| `water_temperature_policy` | how that overlay is applied. |
| `preprocess_backend` | where the root domain's preparation runs: `"cuda"`, `"cpu"` or `"auto"`. Absent is `auto`, which prepares on the CPU when the card reads busy or cannot hold the preparation, so two runs you compare could start from different preparations; naming it pins both. `woof run --preprocess-backend` overrides it. Nests prepare on the card either way. |

Per-domain source orography is declared as `d01`, `d02`, ... keys inside `[case_data.source_orography]`.

`woof run` on a config with **no** `[case_data]` table refuses by name
and lists the required inputs; that refusal and this table are the same
list.

## Tweakable knobs

### `[experiment]`

| TOML key | WRF equivalent | default | allowed | note |
|---|---|---|---|---|
| `diff_opt` | `diff_opt` | 2 | 1, 2, per domain | 1 selects model-coordinate horizontal diffusion with `km_opt = 2` or 4; 2 selects terrain-aware metric stress and scalar diffusion. |
| `mix_full_fields` | `mix_full_fields` | true | bool, per domain | WRF logical, either value. Under `diff_opt = 2` WRF's `false` branch subtracts the 1-D base-state profiles that `real.exe` leaves at zero, so a real-data run mixes identically at either value; `false` is the WRF Registry default and what operational HRRR runs (its namelist omits the key). An ideal.exe wrfinput carrying a nonzero base-state profile that WRF would subtract is refused by name: under `diff_opt = 2` with `false`, `U_BASE`/`V_BASE` (and, with no PBL scheme and `km_opt` other than 4, `T_BASE`/`QV_BASE`, which `vertical_diffusion_2` subtracts); under `diff_opt = 1`, `U_BASE`/`V_BASE` only with `km_opt = 3` and `false` (WRF forms the shear for `diff_opt` 1 or 2, `module_first_rk_step_part2.F:448`, but `tke_rhs` runs only under `diff_opt = 2`, `:888`), plus `U_BASE`/`V_BASE`/`QV_BASE` at either value with no PBL scheme and `kvdif` above 0. Measured on compiled WRF `cal_deform_and_div` (byte-identical in operational HRRR's WRFV3.9 fork and v4.7.1): with zero profiles the two values differ in 7 of 966,854 tensor words, all signed zeros. Under `diff_opt = 1` the coordinate operator mixes theta relative to its initial field for either value. |
| `name` | -- | required | non-empty string | run identity |
| `start_time` | `&time_control start_*` | required | TOML datetime, offset-free | |
| `run_seconds` | `run_days/hours/minutes/seconds` or `end_*` | required | > 0 | |
| `restart_interval_s` | `restart_interval` (minutes in WRF) | required | >= 0; 0 disables | written on the first d01 step at or after each interval, as WRF does |
| `feedback` | `feedback` | 0 | **0 or 1** | 0 is one-way: the outer grid never sees the nest. 1 is two-way, stamped experimental in the run's provenance: every outer step the nest's fields, and its terrain with them, replace the outer grid's under it, so a storm the nest builds is on the outer map. `woof domain --two-way` writes it. One-way consumers refuse a feedback-modified parent. Any other value is refused, and a two-way namelist is never quietly imported one-way |
| `smooth_option` | `smooth_option` | 0 | 0, 1, 2 | the smoother over the nest's area on the outer grid after each two-way write: 1 is WRF's 1-2-1, 2 its smoother-desmoother; read only under `feedback = 1` |
| `blend_width` | `blend_width` | 5 | >= 0 | terrain blend zone; enters the parent-row clearance rule |
| `spec_bdy_width` | `&bdy_control spec_bdy_width` | 5 | >= spec_zone + relax_zone | |
| `smooth_cg_topo` | `&domains smooth_cg_topo` | false | bool | WRF v4.7.1's d01 boundary terrain blend: the outer `spec_bdy_width + blend_width` rows of domain 1's terrain are blended toward the source model's own terrain, bit for bit as WRF's `blend_terrain` does, once at the first time. Needs the source's terrain (its SOILHGT); refused without it |
| `column_chunk` | -- | 3125 | >= 1 | WOOF-only radiation throughput knob; byte-identical across values |
| `physics_mode` | -- | absent (see note) | `"wrf-faithful"` or `"arwen-patched"` | WOOF-only axis selecting WRF-faithful code paths or registered patches. This describes faithfulness to WRF code, not accuracy against observations. Present, it becomes the author of every divergence-ledger key and writes the faithful or patched side of each edge onto every domain; an explicit occurrence of one of those keys in `[shared]` or `[[domain]]` is then refused rather than merged, because a key with two authors runs a value neither of them chose. ABSENT it authors nothing, which is what every configuration written before the axis means -- and the reported mode is still `wrf-faithful`, because no registered patch is applied. The register is PROVENANCE.md, "Divergence ledger v1"; the resolved vector lands in the run receipt |
| `patchset` | -- | `"v1"` | a registered patch-set version | Which frozen ledger set the axis resolves. A version is frozen when it is registered, so a receipt naming `v1` keeps meaning the vector it meant; later entries get a new version beside it |
| `patches` | -- | the whole set | array of ledger entry ids, e.g. `["L4"]` | The single-patch ablation arms. Only under `physics_mode = "arwen-patched"` -- a subset of the patches APPLIED is meaningless when none is. An entry the ledger holds back (SASE's entry gate; the dormant class-C rows) is refused with the gate as the reason |

### `[projection]` and WPS geometry

`map_proj` is one of `"lambert"` (Lambert conformal, either
hemisphere), `"mercator"`, or `"polar"` (polar stereographic, either
pole), with `ref_lat`, `ref_lon`, `truelat1`, `truelat2`, `stand_lon`
-- the WPS `&geogrid` set, all required, all inside the experiment
fingerprint (Mercator and polar consume `truelat1`; `truelat2`
mirrors it). All three projections are transcription-gated at
binary64 against the pinned WRF v4.6.1 `share/module_llxy.F` oracle
(`tests/test_projection_oracle.py`), but their maturity differs:
northern-hemisphere Lambert carries the historical matched WOOF-versus-WRF
comparison, a code-verification check. Mercator, polar stereographic and
southern-hemisphere Lambert have the binary64 projection oracle and finite-state
smoke runs, with no matched-run comparison. A smoke run checks execution and
finiteness, not numerical accuracy. See the worldwide section of
[VERIFICATION.md](VERIFICATION.md) and the projection
maturity rows in [PHYSICS.md](PHYSICS.md). Latitude-longitude
(cylindrical) and rotated grids are refused, as are domains
containing or touching a pole and forcing footprints wider than 180
degrees of longitude. Domain layout (`e_we`/`e_sn`, `parent_id`,
`i/j_parent_start`, `parent_grid_ratio`, `parent_time_step_ratio`)
translates 1:1 with WRF's staggered-to-mass conversion (one fewer
point); child `dx`/`dt` are never hand-typed -- they derive exactly
from the parent chain and hand-typed values are cross-checked, not
copied.

### Vertical grid (`[shared]`)

| TOML key | WRF equivalent | default | allowed | note |
|---|---|---|---|---|
| `e_vert` / `nz` | `e_vert` | required (one of) | nz >= 4 | `nz = e_vert - 1` mass levels |
| `eta_levels` | `eta_levels` | () | 1.0 -> 0.0 strictly decreasing | explicit coordinates are required by config-driven native preparation; for a WRF namelist without them `import-namelist` writes the levels WRF's own generator gives (`auto_levels_opt` 1/2, `dzbot`, `max_dz`, `dzstretch_s`, `dzstretch_u`) and the `run --met-em` door generates them at preparation and records the resolved controls; explicit `eta_levels` bypass generation |
| `p_top` | `p_top_requested` | 0.0 | >= 0, Pa | Registry default 5000 Pa applies on import when omitted |
| `hybrid_opt` | `hybrid_opt` | 0 (legacy) | 0/1 (sigma), 2 (WRF cubic-B) | importer default 2 (Registry) |
| `etac` | `etac` | 0.2 | [0, 1] | the value asked for; preparation lowers it when this run's terrain needs it (below) |
| `ztop` | -- | required | > 0 | WOOF-only scaffold height; real runs derive heights from p_top/eta_levels |

#### The coordinate a run's terrain can order

At `hybrid_opt = 2` the WRF cubic `B(eta)` can only order a column while
its surface pressure stays above a floor set by `etac` and `p_top`; WRF
itself calls a column below that floor fatal
(`dyn_em/nest_init_utils.F:1158-1182`, "tends to be caused by very high
topography", remedy "reduce etac"). At the shipped `etac = 0.2` with
`p_top = 10000` Pa that floor is 46408 Pa, about 6082 m of terrain.

Preparation does not stop there. It surveys every terrain field the run
can touch -- each declared domain's static terrain at its own resolution
(a nest carries higher peaks than its parent), and for a following nest
the whole statics corridor it may traverse -- and sets `etac` to the
largest value that orders the lowest surface pressure it found. `p_top`
is never changed: `etac` is WRF's own named remedy, and it keeps the
model top where you put it.

When the derived value differs from the configured one, preparation says
so in one line naming the column, its height and the value chosen, and
`proof.json` carries a `vertical_coordinate` block with the same numbers
plus every terrain field surveyed. The forecast then runs on the
coordinate the prepared inputs carry, not on the configured one: the
prepared caches hold the coefficient arrays themselves, as WRF's
`wrfinput` holds `C3H`/`C4H`, and the runner adopts the value beside them
after checking that it is at or below the one you configured and that it
orders every prepared column.

Every domain of the run takes that one coordinate, not the root alone: a
nest on the streamed road rebuilds its tile buffer from it, a nest
spawned mid-run is priced on it, and an offline child reads it off the
history's `ETAC` attribute. A domain tree that somehow held two is
refused by name rather than integrated.

Terrain that no positive `etac` orders is still refused, with the
constraint, the column and the remaining remedy (a lower model top).

A preparation with nothing to derive writes the block anyway, at status
`NOT_APPLICABLE`, and its `why` names which of the three reasons applied:
the configuration carries no eta ladder, so no terrain was surveyed;
`hybrid_opt` is 0 or 1, where `B(eta) = eta` leaves no terrain ceiling to
derive; or `hybrid_opt` is 2 over an eta ladder with no segment where
`dB/deta` rises above 1, which the ladder and `etac` set between them,
leaving the surface-pressure floor at zero so no ground can reach it.

### Clock (`[[domain]]`, root)

`time_step` (integer seconds) plus optional `time_step_fract_num` /
`time_step_fract_den` -- WRF's exact rational clock keys. Children
carry no clock: `dt_child = dt_parent / parent_time_step_ratio`
exactly, chained in float32 exactly as WRF chains it.
`history_interval_s` is per-domain. Where it is not a whole number of the
domain's steps, each frame is written on the first step at or after its
interval, as WRF's alarm rings: hourly output at a 54 s step is written at
01:00:18, 02:00:36 and 03:00:00, and one line at the start says so.
`history_begin_s` / `history_end_s` (per-domain, WRF's
`history_begin_*` / `history_end_*`) window the frames: the first frame is
written at `history_begin_s` after the start, rounded up to the domain's
step as WRF's alarm rings, and none after `history_end_s`; absent, every
interval from the start is written. With the adaptive time step on (`use_adaptive_time_step` in
`[shared]`, `docs/ADAPTIVE-TIMESTEP.md`) each domain's step instead follows
its own measured Courant number between `min_time_step` and
`max_time_step`, landing on every output time.

`woof domain` lets a grid of 4 km or finer step up to 12 s per km of its
spacing, 36 s at 3 km, where WRF's own bound is 24 s. It writes
`max_time_step`, `target_cfl = 2.5`, `target_hcfl = 1.1`,
`zadvect_implicit = 1` and `w_crit_cfl = 2.2`: WRF's implicit vertical
advection carries a strong updraft that crosses more than one layer in a
step. Three storm days at 3 km (480 x 400, 8 h, HRRR starts,
`terrain_clock = "pinned"`) ran to their end this way in
40 to 46 percent fewer steps; station temperature and dewpoint errors were
level, wind errors up to 0.11 m/s larger, radar scores level or better. A file you
already have keeps its own step; to give it this one, add those five lines
under `[shared]`. To take WRF's bounds in a new file, delete them, or use
`--clock fixed` for one step throughout. A new file from HRRR also carries
NOAA's `terrain_clock = "pinned"`: its longest step is what the measured
stability map below holds for its ground and wind, and never under WRF's
8 s per km (24 s at 3 km). At 24 s two 3 km cases ran clean where the map
gives 15 and 12 s: 15 March 2025 (slope 0.16, 48 m/s, 6 h) and
Washington's Cascades on 10 December 2025 (slope 0.42, 45 m/s, 4 h); at
36 s the second went unstable within the hour. From every source the wind
aloft limits the longer step as well: it stays under 1.25 dx over the
largest |u| + |v| at any height of the start and boundary data, 30 s at
3 km under 125 m/s. On 13 January 2024 (to 129 m/s) 33 s was noisy at jet
level over three areas of the eastern United States, and 24 and 30 s were not.

With nests on the adaptive clock, `woof domain` also writes
`adaptive_nest_lattice = true` under `[shared]`. The outer grid's step then
need not be the longest its own Courant number allows: among the steps
that hold every domain, the clock takes the one that costs the fewest
nested cell-steps, since a nest steps a whole number of times per outer
step. On a three-domain 250 m tree that ran 6 percent faster. It changes
the answer, it needs `use_adaptive_time_step = true`, and a checkpoint
resumes only under the setting that wrote it. A file you already have
takes it by adding the line; `false` keeps the outer grid's own step.

Steep ground under a strong wind at crest height takes a shorter step.
Before a forecast starts, each domain is read for its steepest slope, its
highest ground and the strongest wind its start state and boundary data
carry over the forecast window from the ground up to that height. Where
the engine's measured stability map (`woof/terrain_clock.py`,
`woof/terrain_clock_map.json`) says the configured step and substep count
do not hold there, the domain runs the smallest whole division of its step
the map holds, with the fewest substeps (the configured count or 6) that
hold it, prints one line saying so and records it under `terrain_clock` in
the run report. A nest's step ratio grows by whatever division its parent
does not already give it, so every cadence stays a whole number of steps.
Under the adaptive clock the held step caps `max_time_step`, and a count
the rule raises becomes `min_time_step_sound`, the fewest substeps that
clock takes whatever step it adapts to. A domain the map holds runs
exactly as configured. The map was measured with fixed steps up to 5 s
per km of grid spacing (15 s at 3 km), and at 3 km up to 40 s: rows of
crests up to 4.5 km and slopes up to 0.4 were tried from 40 s down to 20 s
under 20 to 90 m/s on four and six substeps, and every step that held was
run again for three hours. Where a longer step stopped, the step that held
caps an adaptive `max_time_step` and divides a fixed step above it. A
domain is read against every mapped row as gentle as its ground or
gentler, at every wind up to its own, and a stop seen on any of them
counts: 3 km ground steeper than 0.4, itself measured only to 15 s, is
capped by the stops its gentler rows saw at 20 s, winds above 90 m/s by
those seen at 90 m/s, and a spacing between 2 and 3 km by its 3 km rows.
3 km crests above 4.5 km were measured only to 15 s, so a longer step
seen to stop under the 4.5 km and lower crests, at the same slope and
wind, caps them too: a 5.5 km crest of slope 0.36 under 30 m/s is capped
at 15 s as a 3.9 km one is. Only where nothing read saw a longer step
stop is a longer `max_time_step` left to the adaptive clock's own
vertical and horizontal CFL limits. A cap only ever shortens the step:
one at or above the adaptive clock's own longest step (your
`max_time_step`, or 8 s per km of grid spacing when it is -1, 24 s at
3 km) is not written. Those stops were seen on fixed steps, so the
four-substep rows at 2 and 3 km of crests up to 4.5 km and slopes up to
0.4 (under a 4.5 km crest, to 0.47 at 3 km and 0.48 at 2 km) were also run on the adaptive clock,
for three hours at `max_time_step` from 15 down to 5 s per km, 20 to 60 m/s.
Where every row a domain reads held the longest step tried there, and its
ground is no steeper than the steepest row at its crest, its adaptive clock
is capped at that step (45 s at 3 km, 30 s at 2 km) instead of the fixed-step
stop. That was measured with `target_cfl`, `target_hcfl` and `max_step_increase_pct` up to 1.4, 0.98 and 5. A domain
whose own are higher keeps them and the fixed-step stop, unless that stop is under 8 s per km: there it runs these
three and the longer step, and the line at the start says so.
Where a row saw a longer adaptive step stop, the step it held caps the
clock whatever the fixed rows say, and where a row held none the line
says the domain may still stop. A fixed step reads only the fixed-step
rows. On a 3 km CONUS domain (highest ground about 3.9 km, steepest
slope 0.36), the 36 s `max_time_step` `woof domain` writes is capped
at 27 s under a crest-level wind of 20 m/s and stands under 30 m/s on the
measured targets, since every row read held 45 s on the adaptive clock
there; at 40 m/s it is capped at 15 s,
because 20 s steps stopped there. At 50 and 60 m/s the cap
depends on the configured `time_step`: with 12 s it is 13.5 s, as before;
with the 15 s the domain wizard writes, the clock now takes at least six
substeps with the step capped at 15 s, where before it kept the default
24 s on six. From 70 m/s the cap is 12 s or less with either, as before.
A fixed 3 km step of 15 s or less (the domain wizard
writes 15 s) reads as before. Over that CONUS ground a fixed 18 s or 20 s
runs on six substeps at 30 m/s, and from 40 m/s is halved to 9 s or 10 s.

From 2.8.8 the clock reads every terrain face, not just one number per
domain (`terrain_clock = "local_face"`, the default;
`woof/terrain_clock_local.py`). The reading above takes the steepest
slope, the highest ground and the strongest crest-level wind anywhere in
the domain, even when they are hundreds of km apart. On NCAR's CONUS
benchmarks that put a Plains jet on a mountain face far from it and halved
both published steps, 72 s to 36 s at 12 km and 15 s to 7.5 s at 2.5 km,
although both grids ran clean at NCAR's own steps. The local reading pairs
each face with the crest and wind around it (the wind read at 2.3 times
what the inputs carry there, never under 1.5 times, and never past the
domain-wide wind), reads each pair on the map, and holds the domain to the
least of them. It is never worse than the domain-wide reading: where the
face-by-face reading finds no measured step, or would run a shorter first
or longest step, the domain takes the domain-wide decision, and the run
line and the `terrain_clock` receipt (`never_worse`) say so. On the six
long cases it was checked on, NCAR 12 km now runs 72 s on four substeps,
NCAR 2.5 km 15 s on six, SF Diablo's parent grid has no cap (13.5 s
longest), and LA Santa Ana, Toronto and Boston run what they ran before;
each of those settings held a 48 h or full-window run. `terrain_clock =
"measured"` keeps the domain-wide reading, and a checkpoint written under
it (any checkpoint from before 2.8.8 that did not name the clock) resumes
only under it.

Each `[[domain]]` may also carry an offset-free `start_time`. It defaults to
`[experiment].start_time`; d01 must equal that root start. A delayed child is
dormant until its timestamp, then follows the ordinary parent-state nest
initialization path -- it initializes from the analysis valid at its
activation instant, so that instant must be one the declared inputs decode.
The timestamp must be an exact boundary of its parent's step clock and an
exact external-forcing seam. Its first history frame is the domain's own
analysis frame and carries no `REFL_10CM`, exactly as d01's frame at t = 0
does; every frame after it carries the field. Restart headers persist
`STARTED`/`NOT_STARTED` lifecycle state, so resuming before the timestamp does
not initialize the child early.

Delayed activation runs on `woof run` and on the native prepared domain
tree (`woof go`, `woof sim`), which restores a child prepared from the
analysis at its start or, with `start_from = "parent"`, interpolates it from
its live parent. A route with neither (an external wrfinput/met_em door,
`woof stream`) starts every node at t = 0, so it refuses a delayed
`start_time` by name and tells you which door runs it.

A nest's `start_time` may also fall at or after the run's stop. The nest is
then dormant for the whole run (woof warns): the tree is built and
checkpointed with it `NOT_STARTED`, and a restart leg whose window holds the
timestamp starts it. A cycle of short restart legs (analyse, restart, repeat)
therefore keeps one domain tree from spin-up to the free forecast, with a
late nest born from its analysed parent. A nest whose start equals a run's
stop is not opened at that stop (WRF leaves its integrate loop at the stop
first): it is checkpointed `NOT_STARTED`, writes no frame there, and the next
leg opens it at its first boundary from the restored (analysed) parent and
writes its initial frame.
A start before the run's start is still refused.

External boundary cadence has no whole-hour rule. It must be a positive,
uniform whole-second interval and an exact integer number of d01 steps because
the Davies boundary clock resets at a top-of-step seam. Five-minute forcing is
therefore valid for a 60-second d01 step; 310-second forcing is not
(`310/60 = 31/6` steps). History cadence is independent.

### Constant moving frame

Set `umove` and `vmove` (m/s, default `0.0`) in `[shared]`, or pass them
to `RunConfig`, to translate a flat idealized Cartesian domain at constant
speed. Initial and boundary winds are supplied ground-relative; the model
subtracts the frame once for transport, and surface physics and history
use ground-relative winds. Both zero skips the new path entirely. History
records the speed and ground offset at each output time.

Terrain, real-data land fields, nests, moving nests and Coriolis are
refused: ground geometry would need translation each step, and Coriolis
would need a consistently shifted geostrophic balance. Use a uniform
prescribed surface; evolving soil, urban, lake, ocean and fire fields also
need ground translation. The real-data WRF namelist importer accepts
explicit zero `&dynamics umove/vmove` and refuses nonzero values for the
same geography reason. See [moving-frame.md](../moving-frame.md) for the
direct Python API, boundary conversion and output attributes.

### Dynamics

Shared across domains unless marked per-domain. Every key below is a
consumed `RunConfig` field -- the knob-parity battery
(`tests/test_namelist_import.py`) proves each one lands on the
consuming kernel/module rather than being decorative -- and every one
is importable from a WRF namelist.

**Experimental rain filtering.** In a standalone child TOML, setting
`rain_mix6_off = true` in `[run]` skips sixth-order filtering for rain
mass and its transported number concentration. The default is `false`.
At 320 m the effect varied by storm. In the second trial both 1 km
reflectivity power scores moved farther from the WRF values.

**Which keys a `[[domain]]` table may override.** Exactly these 530,
and no others (`woof/experiment.py`'s `_DOMAIN_RUN_OVERRIDES`):

    madwrf_opt  madwrf_cldinit  madwrf_dt_relax  madwrf_dt_nudge  ra_call_offset
    tc_flux_curve  tc_spray  tc_wave_roughness  tc_wave_source  tc_fetch_m
    tc_horizontal_length_m  tc_spray_partition  numbins  thbinsize  rbinsize
    mindeepfreq  minshallowfreq  shallowcu_forced_ra  auxhist22_interval_s
    auxhist22_begin_s  auxhist22_end_s  auxhist22_outname  frames_per_auxhist22
    z_lev_interval_s  auxhist23_interval_s  auxhist23_begin_s  auxhist23_end_s
    auxhist23_outname  frames_per_auxhist23  p_lev_interval_s  moist_adv_dfi_opt
    obs_nudge_opt  max_obs  fdda_start  fdda_end  obs_nudge_wind  obs_coef_wind
    obs_nudge_temp  obs_coef_temp  obs_nudge_mois  obs_coef_mois  obs_nudge_pstr
    obs_coef_pstr  obs_no_pbl_nudge_uv  obs_no_pbl_nudge_t  obs_no_pbl_nudge_q
    obs_sfc_scheme_horiz  obs_sfc_scheme_vert  obs_max_sndng_gap
    obs_nudgezfullr1_uv  obs_nudgezrampr1_uv  obs_nudgezfullr2_uv
    obs_nudgezrampr2_uv  obs_nudgezfullr4_uv  obs_nudgezrampr4_uv
    obs_nudgezfullr1_t  obs_nudgezrampr1_t  obs_nudgezfullr2_t  obs_nudgezrampr2_t
    obs_nudgezfullr4_t  obs_nudgezrampr4_t  obs_nudgezfullr1_q  obs_nudgezrampr1_q
    obs_nudgezfullr2_q  obs_nudgezrampr2_q  obs_nudgezfullr4_q  obs_nudgezrampr4_q
    obs_nudgezfullmin  obs_nudgezrampmin  obs_nudgezmax  obs_sfcfact  obs_sfcfacr
    obs_dpsmx  obs_rinxy  obs_rinsig  obs_twindo  obs_npfi  obs_ionf  obs_idynin
    obs_dtramp  obs_prt_max  obs_prt_freq  obs_ipf_in4dob  obs_ipf_errob
    obs_ipf_nudob  obs_ipf_init  obs_scl_neg_qv_innov  obs_inputfile  obs_domain_id
    obs_parent_grid_ratio  obs_levelidn  obs_truelat1  obs_truelat2  obs_stand_lon
    hailcast_opt  haildt  hailcast_version  lightning_option  lightning_dt
    lightning_start_seconds  flashrate_factor  iccg_method  iccg_prescribed_num
    iccg_prescribed_den  cellcount_method  cldtop_adjustment  do_radar_ref
    dyn_lightning_option  coul_pos  coul_neg  coul_neu  j_pos  j_neg  j_neu
    cu_physics  shcu_physics  icloud_bl  cudt_minutes  bmj_rad_feedback
    cu_rad_feedback  clos_choice  ishallow  cugd_avedx
    gf_deep_rain_evaporation_booking  ysu_surface_heat_exner  noah_smc_floor_booking
    thompson_rain_snow_closure  rrtmg_lw_model_top  thompson_lamc_updated_rc
    thompson_warm_rime_to_rain  noah_land_ice_rain_runoff
    noah_snow_series_conductivity  kf_capped_downdraft_rain_floor
    diff_metrics_seam_slope  mynn_sfclay_q2_land_cap  pd_adv_west_courant
    eps_deng_w_factor  rhs_ph_specified_x_fourth  afwa_ptype_cloud_top_intent
    rrtm_lw_cold_cloud_ice  diff_6th_rate_per_second  wdm7_rain_fall_conserves_water
    nest_keeps_parent_ice  gf_thin_layer_downdraft  temf_calm_exchange_floor
    morrison_aero_vapour_limit  kf_convective_snow_ratio  shinhong_bep_rural_drag  woof_quirk_corrections  mynn_sfclay_psih_zolzt
    urban_param_file  obstacle_opt  obstacle_file  obstacle_solid_fraction
    obstacle_relax_factor  obstacle_drag_coefficient  obstacle_wall_z0
    obstacle_heat_opt  obstacle_wall_temperature  obstacle_roof_temperature
    obstacle_diffusion_opt
    obstacle_indoor_temperature  obstacle_wall_material  obstacle_roof_material
    nest_loglaw_fill  nest_loglaw_z0
    urban_scale_opt  urban_scale_dx_m
    kf_edrates  maxiens  maxens  maxens2  maxens3  ensdim  cu_diag
    convtrans_avglen_m  sas_pgcon  nsas_dx_factor  shalconv  radt  radt_minutes
    bldt  grav_settling  ra_physics  ra_lw_physics  ra_sw_physics  ra_rrtmg_variant
    wrf_rrtmg_compatibility  o3input  use_mp_re  swrad_scat  diff_6th_factor  epssm
    spec_exp  mp_physics  moist  moist_cq  nest_microphysics_transition  spp_conv
    spp_pbl  km_opt  bl_pbl_physics  sf_sfclay_physics  c_s  c_k  tke_adv_opt
    sfs_opt  m_opt  tke_mix2_off  tke_mix6_off  moist_mix6_off  rain_mix6_off
    diff_6th_factor2  diff_6th_opt  mix_isotropic  mix_upper_bound  isfflx
    tke_heat_flux  tke_drag_coefficient  tke_upper_bound  diff_6th_slopeopt
    diff_6th_thresh  dampcoef  zdamp  emdiv  smdiv  khdif  kvdif  diff_opt
    mix_full_fields  h_sca_adv_order  moist_adv_opt  scalar_adv_opt  tracer_opt
    tracer_adv_opt  tracer_mix2_off  tracer_mix6_off  tracer_pblmix  dm_has_traj
    trajectory_input  v_sca_adv_order  v_mom_adv_order  h_mom_adv_order  rk_ord
    momentum_adv_opt  tke_budget  sase_flux_diag  hmix_k_diag  surface_energy_diag
    rrtmg_spectral_output  radtran_wavelengths  radtran_interval_s  radtran_umu
    radtran_phi  radtran_mol_abs_param  radtran_solver  radtran_streams
    radtran_pseudospherical  radtran_aerosol  multi_perturb  pert_farms
    pert_farms_albedo  pert_farms_aod  pert_farms_angexp  pert_farms_aerasy
    pert_farms_qv  pert_farms_qc  pert_farms_qs  pert_deng  pert_deng_qv
    pert_deng_qc  pert_deng_t  pert_deng_w  pert_thom  pert_thom_qv  pert_thom_qc
    pert_thom_qi  pert_thom_qs  pert_thom_ni  pert_cld3  pert_cld3_qv  pert_cld3_t
    spdt  pert_mynn  pert_mynn_qv  pert_mynn_qc  pert_mynn_t  pert_mynn_qke
    pert_noah  pert_noah_qv  pert_noah_t  pert_noah_smois  pert_noah_tslb
    inflow_perturbation  inflow_perturbation_seed
    inflow_perturbation_amplitude_scale  inflow_perturbation_faces
    box_perturbation  box_perturbation_seed  box_perturbation_faces
    box_perturbation_layers  box_perturbation_offset  box_perturbation_box_cells
    box_perturbation_depth  box_perturbation_richardson
    box_perturbation_theta_ref  box_perturbation_intensity  target_cfl
    target_hcfl  max_step_increase_pct  starting_time_step  starting_time_step_den
    max_time_step  max_time_step_den  min_time_step  min_time_step_den
    min_time_step_sound  time_step_sound  slope_rad  topo_shading  pbl3d_opt
    cloud_shadow_3d  mosaic_urban_canopy  sf_lake_physics  use_lakedepth
    lakedepth_default  lake_min_elev  lake_state_source  lake_state_path
    lake_state_accept_licence  topo_wind  gwd_opt  kim_tofd  tofd_factor
    gwdo_version  gwd_dx_factor  gwd_if_nonhyd  wind_farm_scheme  wind_farm_table
    wind_farm_max_dx_m  wind_farms  windfarm_tke_factor  windfarm_ij
    windfarm_wake_model  windfarm_overlap_method  windfarm_deg  windfarm_induction
    windfarm_fitch_version  windturbines_spec  td_turbgridid  td_hubheight
    td_diameter  td_stdthrcoef  td_cutinspeed  td_cutoutspeed  td_power
    td_turbpercell  td_ewfx  td_ewfy  td_pwfx  td_pwfy  history_interval2_s
    history_interval_change_s  prec_acc_dt  prec_acc_dt1  gsd_diagnostics
    reset_interval1  do_avgflx_em  do_avgflx_cugd  acc_phy_tend  auxhist3_interval
    sf_surf_irr_scheme  irr_daily_amount  irr_start_hour  irr_num_hours
    irr_start_julianday  irr_end_julianday  irr_freq  irr_ph  fmoist_run
    fmoist_interp  fmoist_only  fmoist_freq  fmoist_dt  ifire  fire_boundary_guard
    fire_num_ignitions  fire_ignition_ros1  fire_ignition_start_lon1
    fire_ignition_start_lat1  fire_ignition_end_lon1  fire_ignition_end_lat1
    fire_ignition_radius1  fire_ignition_start_time1  fire_ignition_end_time1
    fire_ignition_ros2  fire_ignition_start_lon2  fire_ignition_start_lat2
    fire_ignition_end_lon2  fire_ignition_end_lat2  fire_ignition_radius2
    fire_ignition_start_time2  fire_ignition_end_time2  fire_ignition_ros3
    fire_ignition_start_lon3  fire_ignition_start_lat3  fire_ignition_end_lon3
    fire_ignition_end_lat3  fire_ignition_radius3  fire_ignition_start_time3
    fire_ignition_end_time3  fire_ignition_ros4  fire_ignition_start_lon4
    fire_ignition_start_lat4  fire_ignition_end_lon4  fire_ignition_end_lat4
    fire_ignition_radius4  fire_ignition_start_time4  fire_ignition_end_time4
    fire_ignition_ros5  fire_ignition_start_lon5  fire_ignition_start_lat5
    fire_ignition_end_lon5  fire_ignition_end_lat5  fire_ignition_radius5
    fire_ignition_start_time5  fire_ignition_end_time5  fire_ignition_start_x1
    fire_ignition_start_y1  fire_ignition_end_x1  fire_ignition_end_y1
    fire_ignition_start_x2  fire_ignition_start_y2  fire_ignition_end_x2
    fire_ignition_end_y2  fire_ignition_start_x3  fire_ignition_start_y3
    fire_ignition_end_x3  fire_ignition_end_y3  fire_ignition_start_x4
    fire_ignition_start_y4  fire_ignition_end_x4  fire_ignition_end_y4
    fire_ignition_start_x5  fire_ignition_start_y5  fire_ignition_end_x5
    fire_ignition_end_y5  fire_lat_init  fire_lon_init  fire_ign_time  fire_shape
    fire_sprd_mdl  fire_crwn_hgt  fire_ext_grnd  fire_ext_crwn  fire_sfc_flx
    fire_heat_peak  fire_tg_ub  fire_smk_scheme  fire_smk_peak  fire_smk_ext
    fire_wind_height  fire_fuel_read  fire_fuel_cat  fire_fmc_read  fire_print_msg
    fire_print_file  fire_fuel_left_method  fire_fuel_left_irl  fire_fuel_left_jrl
    fire_grows_only  fire_upwinding  fire_upwind_split  fire_viscosity
    fire_lfn_ext_up  fire_topo_from_atm  fire_advection  fire_test_steps
    fire_const_time  fire_const_grnhfx  fire_const_grnqfx  fire_atm_feedback
    fire_mountain_type  fire_mountain_height  fire_mountain_start_x
    fire_mountain_start_y  fire_mountain_end_x  fire_mountain_end_y
    delt_perturbation  xrad_perturbation  yrad_perturbation  zrad_perturbation
    hght_perturbation  stretch_grd  stretch_hyp  z_grd_scale  sfc_full_init
    sfc_lu_index  sfc_tsk  sfc_tmn  fire_read_lu  fire_read_tsk  fire_read_tmn
    fire_read_atm_ht  fire_read_fire_ht  fire_read_atm_grad  fire_read_fire_grad
    sfc_vegfra  sfc_canwat  sfc_ivgtyp  sfc_isltyp  fire_lsm_reinit
    fire_lsm_reinit_iter  fire_upwinding_reinit  fire_is_real_perim
    fire_lsm_band_ngp  fire_lsm_zcoupling  fire_lsm_zcoupling_ref  fire_tracer_smoke
    fire_viscosity_bg  fire_viscosity_band  fire_viscosity_ngp  fire_slope_factor
    fuel_crosswalk  sr_x  sr_y  fire_static  fire_fuel_namelist  fire_suppression
    fire_crown  fire_crown_cbh  fire_smoke  fire_nest_check  fire_nest_check_wind

`woof go` accepts a stock WRF directory containing `namelist.input`,
`wrfinput_d0N`, `wrfbdy_d01` and native turbine files. `windfarm_opt=1`
selects Fitch and `windfarm_opt=2` selects MAV. Both require MYNN
(`bl_pbl_physics=5`) with its paired surface layer and `bldt=0`.

Fitch's `windfarm_ij=0` reads geographic `windturbines.txt`;
`windfarm_ij=1` reads `windturbines-ij.txt` containing one-based integer
`i j turbine_type`, with an optional farm id. The same indices apply
independently to each enabled domain, including nests with either feedback
setting. Rows outside that domain's mass grid are ignored. Duplicate
locations remain separate turbines. `windfarm_induction=1` enables the
native WRF induction correction and its native power normalization;
`0` retains the existing Fitch coupling. History includes `POWER` and,
with the updated native coupling, `THRUST` in newtons. The global native
induction switch applies to Fitch domains and is ignored on MAV domains.

MAV uses `windfarm_ij=1` for `windturbines-xy.txt` (`x y farm_id type`)
or `windfarm_ij=2` for `windturbines-ll.txt` (`latitude longitude farm_id type`).
Farm ids group layouts before the native rotation and domain placement.
`windfarm_deg` rotates each domain's farm; `windfarm_wake_model=1..7`
selects the native wake model or ensemble, and
`windfarm_overlap_method=1..4` selects the native overlap rule. Defaults
match WRF. MAV history adds turbine power and its MYNN TKE source.
The [native oracle](../../tools/wind_mav_wrf471_oracle/README.md) gives
source pins, exact replay commands, and the native GM undefined-sort limit.

These modern formats use adjacent `wind-turbine-N.tbl` curves. The Rust reader
retains native REAL*4 rounding, row order, duplicate locations and raw
power curves. The native table header's nominal capacity is MW;
power-curve rows are kW. The decoder converts the header to the JSON
schema's kW. JSON tables already declare coordinates and require
`windfarm_ij=0`. Replacing a table through `woof go --wind-farms` clears
an inherited index mode. Inputs remain anchored to the original namelist
directory when `woof go` stages WRF initial conditions. Active table
identities include every input dependency; turbine-off identities retain
their previous bytes.

The older WRF V3.5 `windturbines_spec="windspec.in"` selector reads nine
fields per row: `grid_id latitude longitude hub_height_m rotor_diameter_m
standing_ct rated_power_mw cut_in_m_s cut_out_m_s`. It uses the native analytic
coefficient function and base geopotential, without an adjacent turbine table.
The Rust reader preserves row order, duplicate turbines and float32 parameters;
each domain owns rows bearing its grid ID. Select it from a stock namelist or
set `windturbines_spec` in the domain configuration. It requires the same
MYNN5/surface5 pairing and every-step PBL call as modern turbines.

`windturbines_spec="ideal"` takes `td_turbgridid`, the one-based southwest
corner `td_pwfx,td_pwfy`, cell extents `td_ewfx,td_ewfy`, turbine density
`td_turbpercell`, and the six `td_*` rotor/coefficient parameters listed above.
The native rectangle is clipped to the selected domain. History includes
`TKE_WINDFARM`, `WIND_TKE_SOURCE` and `WIND_TKE_SOURCE_MAX`; this native
generation defines no power diagnostic. It cannot be combined with modern
`windfarm_opt` physics or its induction switch. Native V3.5 leaves turbine
indices at `-999` for file input with all-zero geographic coordinates, so that
documented pseudo-real mode names the native defect and refuses; use `ideal`
for a rectangular idealized farm. Source pins and capture instructions are in
the [legacy oracle](../../tools/wind_legacy_wrf35_oracle/README.md).

`hailcast_opt` and `haildt` select the GPU WRF HAILCAST hail diameter per
domain (see the physics table below), and `hailcast_version` its stone
model: `wrf_39_noaa` (default, the HAILCAST in NOAA's operational HRRR v4),
`wrf_461` (WRF v4.6.1's) or `wrf_481` (WRF v4.8.1's: the ice-factor ramp
divides by 7 where the other two divide by 5). `lake_state_source` picks the lake
initial-state row from `woof/data/surface_obs/lake-state-sources.v1.toml`
(`auto` and `forcing` are the two built-in choices; `era5` reads ERA5's
FLake lake state keylessly from the Google ARCO mirror, and `auto+era5` uses
GLSEA where it covers and ERA5 elsewhere). The analysis sets a
lake's ice as well as its temperature: a lake it has at least half frozen (2 %
with `fractional_seaice = 1`) runs as ice, and the others as open water
([lake-state-initialization.md](../lake-state-initialization.md)). A research-only row
also needs `lake_state_path`, its acquired CF NetCDF file, and
`lake_state_accept_licence` set to that row's licence string.
`woof go --lakes clm|ic|off` writes `sf_lake_physics` and the lake-state keys
in `[shared]` (removing them per domain) in a launched copy of the experiment;
`use_lakedepth`, `lakedepth_default` and `lake_min_elev` are left as set
([lakes.md](../lakes.md)).

`clos_choice` and `ishallow` configure the Grell-Freitas cumulus scheme
(`cu_physics = 3`): which closure the deep scheme uses (0, the default,
is the mean of all sixteen members; 1 to 16 run one member alone, with
a warning that only 0 has been compared against WRF), and whether the
shallow scheme runs. They are per domain because the scheme they
configure is, and they are validated inert on any domain that does not
select `cu_physics = 3`. On a tree where some domains run Grell-Freitas
and others do not, a value in `[shared]` reaches the Grell-Freitas
domains and leaves the others at 0; a value written into a non-Grell
domain's own table is refused. The HRRR route writes both keys into its
namelists, where WRF reads each once for the whole run, so on that
route every Grell-Freitas domain of a tree takes the same values.

`gf_deep_rain_evaporation_booking` (default `true`; correct-mode finding
FQ1) is a correction to Grell-Freitas's deep surface rain, on the same
per-domain terms as `clos_choice`. It is read only on a domain that
selects `cu_physics = 3`. WRF's `cup_output_ens_3d` books the downdraft
evaporation that detrained condensate cannot supply as extra surface rain
instead of subtracting it, while the vapour tendency already holds that
water. With `true`, the deep rain is reduced by that amount, so the deep
column budget closes; every tendency is unchanged. `false`, and exact
mode, keep WRF's arithmetic. It is not a WRF
namelist key, so it is set in the TOML (or as `--physics
gf_deep_rain_evaporation_booking=true` on the hex WOOF arm). See the
Grell-Freitas notes in [PHYSICS.md](PHYSICS.md#cumulus-cu_physics).

`ysu_surface_heat_exner` (default `true`; finding FQ2) is a correction to
YSU's surface heat flux (`bl_pbl_physics = 1`, either `ysu_version`),
per domain on the same terms. WRF's `bl_ysu.F90` adds `HFX` to potential
temperature as a temperature flux and converts the tendency back with
pi, so the surface heat enters as `HFX*pi` (4.5% short at 850 hPa). With
`true`, every use of `HFX` takes the theta flux `HFX/pi` at the lowest
level, so the surface heat enters as `HFX`. Not read with BEP/BEM
(`sf_urban_physics` 2 or 3), where YSU takes the urban heat sources
instead; the run receipt lists FQ2 as uncorrected there. Off, and in exact
mode, the arithmetic is WRF's word for word.
It is not a WRF namelist key; set it in the TOML.

`noah_smc_floor_booking` (default `true`; finding FQ4) is a correction to
Noah's soil-moisture floor (`sf_surface_physics = 2`), per domain on the
same terms. WRF's SSTEP raises a layer below 0.02 to 0.02 and books the
water it adds nowhere. With `true`, that water comes from the layer below,
and past the bottom layer from the drainage `RUNOFF3` (`udrunoff`), which
can then be negative. It is not read with a WRF-Hydro coupling, whose
drainage must not go negative. Off, and in exact mode, the arithmetic is
WRF's word for word. It is not a WRF namelist key; set it in the TOML.

`thompson_rain_snow_closure` (default `true`; finding FQ5) is a
correction to Thompson's rain-snow collection (`mp_physics = 8`, `28` or
`38`, every `thompson_version`), per domain on the same terms. Below 0 C
(wet bulb) WRF limits the rain and snow losses but never re-pairs the
graupel gain, so graupel is created when collection nearly exhausts rain or
snow. With `true`, the gain is set to what rain and snow lose after their
limiters, floored at zero (snow then takes only what rain lost). Off, and in exact mode, the arithmetic is WRF's word for word. It
is not a WRF namelist key; set it in the TOML.
`rrtmg_lw_model_top` (default `true`; finding FQ6) is a correction to the
legacy RRTMG longwave (`ra_lw_physics = 4`, or the `ra_physics = 4`
aggregate, with `ra_rrtmg_variant = "rrtmg_legacy"`), per domain on the same
terms. WRF's `module_ra_rrtmg_lw.F` matches its standard-profile
temperature to the column in a loop that starts at `kte+1`, so it
overwrites the model-top interface temperature (from `t8w`) and the top
layer's (from `t3d`) and anchors the profile at the interface below the top.
With `true` both are kept and the profile is anchored at the model-top
interface. Not read by RTE+RRTMGP. Off, and in exact mode, the arithmetic
is WRF's word for word. It is not a WRF namelist key; set it in the TOML.
`diff_metrics_seam_slope` (default `true`; finding FQ12) is a correction to
the diffusion metrics where WRF's mixing package runs on a periodic axis, per
domain on the same terms. WRF's `compute_diff_metrics`
(`module_diffusion_em.F`) fills the slopes `zx` / `zy` at a periodic seam
for `k = 1..ktf` only, so the top w level at the seam keeps its initial
zero while every other column carries its slope. With `true` the top level
is filled too, which is what the engine ran before the option existed; off,
and in exact mode, the seam is WRF's word for word. Bounded axes and other
`diff_opt` values do not read it. It is not a WRF namelist key; set it in
the TOML.
`pd_adv_west_courant` (default `true`; finding FQ13) is a correction to the
positive-definite transport (`moist_adv_opt = 1`) on a specified or
nested domain (woof runs no PD transport on an open axis), per domain on
the same terms. WRF's
`advect_scalar_pd` (`module_advect_em.F`, `i == ids+1`) forms the Courant
number of the second-order west face as `(ru/mu)*dt/dx`, where every other
face, the east one included, forms `ru*dt/dx/mu`; WRFPLUS's TL/AD repeats
it. The two round differently, so in those builds a mirrored flow is not
advected as the mirror. With `true` the west face takes every face's
order, in the strict primal and the WRFPLUS PD TL/AD together; the key is
scoped by `moist_adv_opt`, so on such a domain the scalar, tracer, chem and
TKE PD launches take the same order, and with `moist_adv_opt` other than 1
they keep WRF's. Off, and in exact mode, the face is WRF's
word for word. The default build's face never carried WRF's order, so only
a strict `GPUWM_WRF_EXACT=1` build and the TL/AD move. A periodic x axis
does not read it. It is not a WRF namelist key; set it in the TOML.

`eps_deng_w_factor` (default `true`; finding FQ16) is a correction to
WRF-Solar EPS's Deng hook (`multi_perturb = 1`, `pert_deng`,
`shcu_physics = 5`), per domain on the same terms. WRF's
`Add_multi_perturb_shcu_perturbations` scales w by `pert_deng_t`
(`module_shallowcu_driver.F:724`), while the matching Remove divides it by
`pert_deng_w` (`:760`), so `pert_deng_w` alone never perturbs the w Deng
reads. With `true` the Add reads `pert_deng_w`; off, and in exact mode, it
is WRF's word for word. It is not a WRF namelist key; set it in the TOML.

`afwa_ptype_cloud_top_intent` (default `true` in correct mode, `false` in exact mode or with the correction umbrella off; finding FQ18) is a correction
to WRF's AFWA precipitation type (`afwa_ptype_opt = 1`). WRF writes the
cloud-top test as `rh .gt. 80 .and. saturation .eqv. .false.`, which
Fortran reads as `(rh .gt. 80 .and. saturation) .eqv. .false.`, so the
cloud top is re-taken at every level that is not a saturated
continuation. With `true` the cloud top is the first level from the top
above 80% RH, taken again only after a level at or below 70% ends that
moist layer; off, and in exact mode, it is WRF's reading word for word.
It is not a WRF namelist key; set it in the TOML. The hex AFWA
diagnostics keep WRF's reading.

`rrtm_lw_cold_cloud_ice` (default `true` in correct mode, `false` in exact mode or with the correction umbrella off; finding FQ19) is a correction
to WRF's RRTM longwave (`ra_lw_physics = 1`) under a microphysics scheme
without a cloud-ice species (WSM3, `mp_physics = 3`; Eta Ferrier, `95`).
RRTMLWRAD moves cloud below 273.15 K out of the liquid column to radiate
it as ice, then overwrites the ice column with the driver's `QI3D`, the
zero dummy moisture slot for such a scheme, so the longwave sees no cold
cloud at all. With `true` the cold cloud is radiated as ice, as Dudhia's
shortwave does; off, and in exact mode, it is WRF's arithmetic word for
word. It is not a WRF namelist key; set it in the TOML.

`diff_6th_rate_per_second` (default `true` in correct mode, `false` in exact mode or with the correction umbrella off; finding FQ20) is a correction
to WRF's sixth-order filter (`diff_6th_opt = 1` or `2`), per domain on the
same terms. WRF sizes the filter as a fraction of the 2dx mode removed
every step, `diff_6th_coef = diff_6th_factor*0.015625/(2*dt)`, inside a
tendency integrated over `dt`, so its damping per second goes as `1/dt`
and the solution does not converge as the step shrinks. On a 10 m urban
LES, doubling `dt` from 0.075 s to 0.15 s doubled the near-ground
vertical-velocity variance. With `true`, `diff_6th_factor` (and the fork
form's `diff_6th_factor2`) is the fraction removed per step at WRF's step
guideline, 6 s per km of the finer grid spacing (0.06 s at 10 m, 18 s at
3 km), and is composed over the run's own `dt`, so the damping per second
is the same at every step. At the guideline step it is WRF's factor; a
run whose `dt` is longer than the guideline filters more per step, and a
shorter one less. Off, and in exact mode, the factor is WRF's per-step
fraction word for word. It is not a WRF namelist key; set it in the TOML.

`wdm7_rain_fall_conserves_water` (default `true` in correct mode, `false` in
exact mode or with the correction umbrella off; finding FQ21) is a
correction to WRF 4.8.1's WDM7 rain fall (`mp_physics = 26` with
`wdm7_version = "wrf_481"`), per domain on the same terms. WRF caps the
rain arriving at a level by what the level above still holds, after that
level was emptied in the same sweep, so rain is lost where a level drains
most of its content in one substep. With `true` a level receives the rain
the level above gave up, and the column's water closes. On storm columns
the loss is below 0.2% of the rain at 6 to 20 s steps and reaches 10 to
14% in the heaviest column at 60 s. Off, and in exact mode, the rain fall
is WRF's. It is not a WRF namelist key; set it in the TOML.

`nest_keeps_parent_ice` (default `true` in correct mode, `false` in exact
mode or with the correction umbrella off; finding FQ22) is set on a two-way
Kessler nest (`mp_physics = 1`) whose parent runs Thompson
(`mp_physics = 8`), or on a two-way WSM5 nest (`mp_physics = 4`) whose parent
carries graupel or hail. WRF allows neither pair. The nest
must cover the full depth, or be a Kessler partial-depth band with
`carry_fallout` on (the default in correct mode); any other band ignores the key. A Kessler nest carries no
ice, and a WSM5 nest no graupel, so there "ice" below means graupel and hail. With
`true` its feedback leaves the parent's cloud ice, snow and graupel alone,
and the parent's microphysics is held on exactly the columns the nest feeds
back, because the parent would otherwise freeze the nest's supercooled water
every step, keep the ice and be given the water again. Rain at the ground
there is the nest's. The kept ice moves with the parent's wind but does not
fall, melt or grow until it leaves the nest. Off, the nest writes zero ice
into the parent. It is not a WRF namelist key; set it in the TOML.

`bioemi_ket_added_once` (default `true` in correct mode, `false` in exact
mode or with the correction umbrella off; finding FQ23) is a correction to
WRF-Chem's simple Guenther biogenic emissions (`bio_emiss_opt = 1`, RADM2
and RADM2SORG). WRF's `add_biogenics` adds the biogenic ketone (`ket`)
flux in its common block and again in a block meant for CRIMECH, whose
guard RADM2 also passes, so RADM2's ket gets twice its biogenic emission.
With `true` it is added once; every other species is the same either way.
Off, and in exact mode, the add is WRF's. It is not a WRF namelist key;
set it in `[shared]`.

`kf_convective_snow_ratio` (default `true` in correct mode, `false` in exact
mode or with the correction umbrella off; finding FQ27) is a correction to
the snow ratio Noah (`sf_surface_physics = 2`) reads under the Kain-Fritsch
family (`cu_physics = 1`, `10`, `11`), per domain on the same terms. KF's
frozen convective precipitation reaches the ground frozen in KF's own heat
budget unless its downdraft melts it, but WRF gives it to Noah as rain:
Noah types all of `RAINBL` with the microphysics' snow ratio. With `true`
Noah reads the frozen share of all of `RAINBL`, KF's own share (0 where it
melts, else its ice over its total precipitation) weighted by its rain; the
`SR` history field stays the microphysics'. Off, and in exact mode, it is
WRF's word for word. It is not a WRF namelist key; set it in the TOML.

`thompson_warm_rime_to_rain` (default `true` in correct mode, `false` in
exact mode or with the correction umbrella off; finding FQ26) is a
correction to Thompson's riming at or above 0 C (`mp_physics = 8`, `28` or
`38`, every `thompson_version`), per domain on the same terms. WRF lets
snow and graupel collect cloud water at every temperature, books what they
collect above 0 C as snow and graupel with no freezing heat, and then melts
it with Lf cooling. WRF's own `dt > 120 s` branch sends that water to rain
instead. With `true` the branch is taken at every `dt` (the hail-aware
scheme also drops the rime volume that went with the mass); off, and in
exact mode, it is WRF's word for word. It is not a WRF namelist key; set it
in the TOML.
`noahmp_dvic_defined_start`, `noahmp_dvic_capacity_base_floor` and
`noahmp_dvic_i0_moisture_floor` (default `true` in correct mode, `false` in
exact mode or with the correction umbrella off; findings FQ28, FQ29 and
FQ31) are corrections to Noah-MP's dynamic VIC
surface runoff (`sf_surface_physics = 4` with `opt_run = 8`). Where the
inflow exceeds the point infiltration capacity, WRF's `DYNAMIC_VIC` hands
its first saturation-excess call a depth it never set; that call picks the
routine's iteration. woof's port keeps a NaN there, which always takes the
third iteration. With `noahmp_dvic_defined_start = true` the depth starts at
`MIN(I_MAX - I_0, DP)`, the value the routine's sibling branch sets before
the same call. The third iteration then raises VIC's infiltration-curve
base, `1 - (DP - R1)/(FMAX*DT)`, to the power `BB + 1`; past the curve's
domain the base is negative and the column's surface runoff is NaN. With
`noahmp_dvic_capacity_base_floor = true` the base is floored at 0, the
routine's own other branch. A soil substep can leave the top layers' moisture
below zero, and the routine's infiltration capacity `I_0` then raises a
negative relative moisture to a fractional power; with
`noahmp_dvic_i0_moisture_floor = true` that moisture is floored at 0, the
floor the routine sets after infiltrating. Every other `opt_run` runs the
same words either way. Off, and in exact mode, the words are those of WRF's
routine built with gfortran, including where the runoff would be NaN: there
gfortran's final `MIN(RUNSRF, QINSUR)` runs all the inflow off. They are not
WRF namelist keys; set them in `[shared]`.

`gf_thin_layer_downdraft` (default `true` in correct mode, `false` in exact
mode or with the correction umbrella off; finding FQ33) is a correction to
WRF's Grell-Freitas cumulus (`cu_physics = 3` with `cu_gf_version =
"gfl_873b414"`), per domain on the same terms. WRF scales the downdraft's
profile with a gamma function that overflows once the layers near the
downdraft's start are thinner than about a tenth, in pressure, of the depth
below it, and the column's tendencies are then NaN. With `true` a
product that does not overflow takes its place, only in those columns; every
other column keeps WRF's words. It is not WRF's constant, but the profile is
divided by its maximum afterwards, so its size cancels to rounding. Used in
every column as a test, it moved the tendencies of columns that WRF finishes by
about 2e-5 of the column's largest value at 49 levels and by up to 3e-4 on
grids of 256 to 1,024. Off, and in exact mode, the column is NaN as
in WRF. It is not a WRF namelist key; set it in the TOML.

`temf_calm_exchange_floor` (default `true` in correct mode, `false` in exact
mode or with the correction umbrella off; finding FQ24) is a correction to
WRF's TEMF surface layer (`sf_sfclay_physics = 10`), per domain on the same
terms. WRF keeps the scheme's velocity scale at 0.01 m/s or more from one step
to the next, but computes the step's heat and moisture exchange before
applying that floor. In still air on the first step the exchange is exactly
zero, the land surface divides by it, and skin temperature and heat flux are
NaN. With `true` the exchange uses the floored scale. Points whose scale is
above 0.01 m/s keep WRF's words. Off, and in exact mode, the arithmetic is
WRF's. It is not a WRF namelist key; set it in the TOML.

`morrison_aero_vapour_limit` (default `true` in correct mode, `false` in exact
mode or with the correction umbrella off; finding FQ25) is a correction to
WRF's aerosol-aware Morrison microphysics (`mp_physics = 40`), per domain on
the same terms. In air near 160 K, WRF can form more new ice in one step than
the cell has vapour, and leaves the vapour negative (about -4e-6 kg/kg in the
test case). With `true` the new ice and the heat it releases are scaled to the
vapour that is there, so water and energy still balance. It acts only in cells
whose processes would take more vapour than there is, and in cells that arrive
with negative vapour; other columns keep WRF's words. Off,
and in exact mode, the arithmetic is WRF's. It is not a WRF namelist key; set
it in the TOML.

`eclipse_dims_every_shortwave` (default `true` in correct mode, `false` in
exact mode or with the correction umbrella off; finding FQ32) is a
correction to WRF's solar eclipse (`ra_sw_eclipse = 1`) for the shortwave
schemes WRF's radiation driver hands no obscuration: CAM
(`ra_sw_physics = 3`), Fu-Liou-Gu (`7`), RRTMG-K (`14`) and GFDL Eta
(`99`). WRF radiates the full sun under the shadow there. With `true` their
shortwave fluxes and heating are dimmed by `1 - obscur` after the call, as
the schemes WRF does dim are; with `false`, and in exact mode, they are
WRF's undimmed words. Other shortwave schemes are the same either way. It
is not a WRF namelist key; set it in `[shared]`.

`rhs_ph_specified_x_fourth` (default `true` in correct mode, `false` in exact mode or with the correction umbrella off; finding FQ17) is a correction
to WRF's `rhs_ph` geopotential advection (`h_sca_adv_order = 5` or `6`) on
a specified or nested domain, per domain on the same terms. WRF starts the
sixth-order x loop at `ids+3` there and adds the fourth-order pickup at
`ids+2`/`ide-3` only under `open_xs`/`open_xe`, while the y pickup tests
`open_ys .or. specified`, so x mass columns 2 and `nx-3` get no x-direction
geopotential advection. With a fast flow across a nest's west boundary
that column drives a growing 2-dz u/phi mode in the relaxation zone (a
10 m nest under a 52 m/s jet: unstable at dt 0.1 s with WRF's form, stable
with the correction; docs/dev/URBAN-LES-SPEED.md). With `true` those
columns take the y axis's fourth-order stencil; off, and in exact mode,
they are WRF's word for word. It is not a WRF namelist key; set it in the
TOML.

`thompson_lamc_updated_rc` (default `true`; finding FQ7) is a correction to
the aerosol-aware Thompson's cloud-water balance (`mp_physics = 28` or `38`,
every `thompson_version`), per domain on the same terms. WRF's
`module_mp_thompson.F` (:3003) forms the cloud slope `lamc` from the entry
cloud mass `rc(k)` after the sources have updated it to `xrc`. The sources
only remove cloud water, so `xrc <= rc(k)` and the mean size comes out too
large: the clamp, and the cloud number it rediagnoses, answer a mass the
cloud no longer holds (a spurious clamp at `2*D0r`, or a missed one at
`D0c`). With `true`, `lamc` is formed from `xrc`; the WRF 3.9 fork's column
(strict `GPUWM_WRF_EXACT=1` only) carries the same correction, in effect there
only when the key is set `true` by hand. The classic Thompson
(`mp_physics = 8`) holds a fixed droplet number that no output carries and
does not read it. Off, and in exact mode, the arithmetic is WRF's word for
word. It is not a WRF namelist key; set it in the TOML.

`noah_land_ice_rain_runoff` (default `true`; finding FQ8) is a correction to
Noah's land-ice arm (`sf_surface_physics = 2`, `SFLX_GLACIAL`), per domain
on the same terms. WRF's `module_sf_noahlsm_glacial_only.F` keeps liquid rain
in `PRCPF` (:287) and converts it to `PRCP1` (:912), which nothing reads,
and books only the snowmelt as the surface runoff (`RUNOFF1 = SNOMLT/DT`,
:406), so rain on a glacier leaves the water budget. With `true`, the rain
is added to `RUNOFF1` (`sfcrunoff`). Snow and freezing rain, which WRF adds
to the pack, are unchanged. A WRF-Hydro coupling carries it: the glacial arm
writes only `sfcrunoff`, never the routing planes. Off, and in exact mode,
the arithmetic is WRF's word for word. It is not a WRF namelist key; set it
in the TOML.

`noah_snow_series_conductivity` (default `true`; finding FQ9) is a
correction to Noah's soil heat flux under snow (`sf_surface_physics = 2`),
per domain on the same terms. WRF's `module_sf_noahlsm.F` (`SFLX`) computes
the series (harmonic) conductivity of the snowpack and the half first soil
layer, `DF1H` (:649), and never reads it; the flux blends the
thickness-weighted arithmetic mean `DF1A` (:656, :663), the conductivity of
layers side by side, though the heat crosses them in series. With `true`,
`DF1H` is blended with the snow-free `DF1` by the snow cover, as WRF's own
commented lines at :654-655 weigh it. A snow-free point is unchanged and a
fully covered one (`SNCOVR > 0.97`, `DF1 = SNCOND`) is unchanged to
rounding; the choice of the series mean is a physical judgement, not scored
against observations. Off, and in exact mode, the
arithmetic is WRF's word for word. It is not a WRF namelist key; set it in
the TOML.

`mynn_sfclay_q2_land_cap` (default `true`; finding FQ10) is a correction to
the MYNN surface layer's 2 m mixing ratio (`sf_sfclay_physics = 5`,
`mynn_sfclay_variant = "wrf_461"`), per domain on the same terms. WRF's
`module_sf_mynn.F:1149` caps Q2 at `1.05*QV1D` at every point, water
included, while the surface driver's cap of that limit
(`module_surface_driver.F:4452-4456`) runs over land only. With `true` the
cap runs where `XLAND < 1.5` only; Q2 is the only output that moves. Off, and
in exact mode, the arithmetic is WRF's word for word. It is not a WRF
namelist key; set it in the TOML.

`kf_capped_downdraft_rain_floor` (default `true`; finding FQ11) is a
correction to the Kain-Fritsch family (`cu_physics = 1` KF-eta, `10` KF-CuP,
`11` MSKF), per domain on the same terms. When the scheme caps the
downdraft (`DDINC = TRPPT/TDER`), binary32 `TDER*DDINC` can round above
`TRPPT`, and WRF's bare `PPTFLX = TRPPT - TDER` is then a few ulp negative,
so `RAINCV` is negative for the whole `NCA` window. With `true` the flux is
floored at zero, the float64 answer. Not read by the previous KF
(`cu_physics = 99`). Off, and in exact mode, the arithmetic is WRF's word
for word. It is not a WRF namelist key; set it in the TOML. A checkpoint
written before the key resumes as its build ran: KF-eta and MSKF floored
unconditionally, so such a checkpoint continues in correct mode and is
refused by name in exact mode; KF-CuP did not, so it continues in exact
mode.

`woof_quirk_corrections` (default unset) is the umbrella over the
corrections of WRF 4.7.1 / MPAS v8.4.2 quirks (`woof/quirk_corrections.py`).
They follow the physics mode: unset, every correction is on in correct
mode (the default) where its scheme runs, and off in exact mode, where the
run is the WRF / MPAS oracle's arithmetic word for word (parity tests run
there). On the WRF route exact mode is a strict `GPUWM_WRF_EXACT=1`
process, or every correct-mode key set `false` (the thirteen WRF-route keys
below are correct-mode findings FQ1-FQ13, in the table under "Correct
mode"); on the hex door it is `--physics-mode exact`; in an MPAS-Ocean,
MALI or MPAS-Seaice config dict it is `config_physics_mode = 'exact'`.
A correction's own key, when set, wins over the mode, which is how one is
turned off in correct mode or on in exact mode. `"all"` and `"none"` turn
every correction on and off whatever the mode; a key set the other way
next to `"all"` is refused by name, and a key set next to `"none"` wins. A correction whose scheme the run does
not carry is inert. Per domain. The same key works
in the MPAS config dicts, and the hex door takes it as
`--quirk-corrections all|none`. The MPAS-Seaice corrections are names: with the umbrella unset, the
names given in `woof_v842_corrections` are the whole set (naming fewer
turns the others off), and the seaice velocity set-up's named corrections
likewise. In correct mode, or under `"all"`, these are on:

- WRF route (RunConfig): `gf_deep_rain_evaporation_booking = true`
  (`cu_physics = 3`), `ysu_surface_heat_exner = true`
  (`bl_pbl_physics = 1`), `mynn_sfclay_psih_zolzt = true`
  (`sf_sfclay_physics = 5` with `mynn_sfclay_variant = "wrf_461"`),
  `noah_smc_floor_booking = true` (`sf_surface_physics = 2`),
  `thompson_rain_snow_closure = true` (`mp_physics = 8`, `28` or `38`),
  `rrtmg_lw_model_top = true` (`ra_lw_physics = 4` with
  `ra_rrtmg_variant = "rrtmg_legacy"`), `thompson_lamc_updated_rc = true`
  (`mp_physics = 28` or `38`), `noah_land_ice_rain_runoff = true`,
  `noah_snow_series_conductivity = true` (both `sf_surface_physics = 2`),
  `mynn_sfclay_q2_land_cap = true`
  (`sf_sfclay_physics = 5` with `mynn_sfclay_variant = "wrf_461"`),
  `kf_capped_downdraft_rain_floor = true`
  (`cu_physics = 1`, `10` or `11`), `diff_metrics_seam_slope = true`
  (where WRF's mixing package runs on a periodic axis),
  `pd_adv_west_courant = true` (`moist_adv_opt = 1`, specified or nested)
  `eps_deng_w_factor = true` (`pert_deng` under `shcu_physics = 5`) and
  `rhs_ph_specified_x_fourth = true` (`h_sca_adv_order = 5` or `6`,
  specified or nested), `afwa_ptype_cloud_top_intent = true`
  (`afwa_ptype_opt = 1`), `rrtm_lw_cold_cloud_ice = true`
  (`ra_lw_physics = 1`), `diff_6th_rate_per_second = true`
  (`diff_6th_opt = 1` or `2`), `wdm7_rain_fall_conserves_water = true`
  (`mp_physics = 26`, `wdm7_version = "wrf_481"`),
  `nest_keeps_parent_ice = true` (`mp_physics = 1` or `4` on a nest),
  `bioemi_ket_added_once = true` (`bio_emiss_opt = 1`),
  `thompson_warm_rime_to_rain = true` (`mp_physics = 8`, `28` or `38`),
  `kf_convective_snow_ratio = true` (`cu_physics = 1`, `10` or `11` with
  `sf_surface_physics = 2`),
  `noahmp_dvic_defined_start = true`,
  `noahmp_dvic_capacity_base_floor = true`,
  `noahmp_dvic_i0_moisture_floor = true` (all `sf_surface_physics = 4`
  with `opt_run = 8`),
  `gf_thin_layer_downdraft = true` (`cu_physics = 3`,
  `cu_gf_version = "gfl_873b414"`),
  `temf_calm_exchange_floor = true` (`sf_sfclay_physics = 10`),
  `morrison_aero_vapour_limit = true` (`mp_physics = 40`),
  `eclipse_dims_every_shortwave = true` (`ra_sw_physics = 3`, `7`, `14` or
  `99` with `ra_sw_eclipse = 1`) and `shinhong_bep_rural_drag = true`
  (`bl_pbl_physics = 11` with `sf_urban_physics = 2` or `3`).
- Hex regional route: `--undriven-species-boundary wrf-flow-dependent`
  (a regional run, `--lbc-dir`, on the WOOF-physics one-card drivers; it
  stays off on local time stepping, partial nest and the partitioned
  same-host executor, which do not carry it). The MPAS v8.4.2 suite route
  carries it on one card only when the flag is given, and then drives only
  the species the boundary files hold, as WRF does; the umbrella leaves
  that route native. The door's
  `--quirk-corrections all` sets only this flag: the RunConfig keys above
  are not hex flags.
- MPAS-Ocean: `woof_land_ice_isomip_freezing_salinity =
  'boundary_layer_salinity'`, `woof_bottom_drag_dry_edges = 'skip'`,
  `woof_rayleigh_bottom_friction = 'corrected'`, `woof_redi_k33 =
  'kappa'`, `woof_kpp_surface_flux_time_level = 'current'`,
  `woof_exponential_decay = 'rate'`, `woof_ideal_age_mask = 'surface'`,
  `woof_e3sm_outside_columns = 'fill'` (the E3SM ocean lane),
  `woof_del4_tensor_viscosity = 'corrected'`,
  `woof_land_ice_hj_transfer_velocity = 'friction_velocity'`,
  `woof_land_ice_hj99_advdiff = 'run'`,
  `woof_global_stats_land_ice_area = 'zero'`,
  `woof_layer_volume_max = 'max'`,
  `woof_surface_velocity_edges = 'all'`,
  `woof_mld_density_gradient_fallback = 'gradient'`,
  `woof_mld_quadratic_endpoints = 'endpoints'`,
  `woof_time_series_stats_first_window = 'reset'`,
  `woof_time_series_stats_duration_truncation = 'duration'`,
  `woof_time_series_stats_reset_xtime_end = 'end'`,
  `woof_hf_level_search = 'grid'`,
  `woof_hf_layer_average_weight = 'layer'`,
  `woof_hf_dry_edge_velocity = 'zero'` and
  `woof_hf_transport_divergence = 'computed'`; the E3SM v3.2.0 ocean lane's
  `woof_e3sm_framework_constants = 'r8'`, `woof_e3sm_ri_unset_levels =
  'fill'`, `woof_e3sm_vmix_bottom_interface = 'zero'`,
  `woof_e3sm_eddy_mld_reference = 'column'`,
  `woof_e3sm_ab2_filtered_thickness = 'filtered'`,
  `woof_e3sm_redi_short_edges = 'column'`,
  `woof_e3sm_redi_one_level_edges = 'once'`,
  `woof_e3sm_frazil_skipped_columns = 'carry'`,
  `woof_e3sm_frazil_melt_heat = 'close'`,
  `woof_e3sm_tidal_reference_day = 'calendar'`, `woof_e3sm_tidal_ssh = 'once'`,
  `woof_e3sm_tidal_source_tracers = 'carry'`, `woof_e3sm_wave_drag_depth = 'column'`,
  `woof_e3sm_pp_background = 'keep'`, `woof_e3sm_langmuir_calm = 'no waves'`,
  `woof_e3sm_gotm_redi = 'keep'`, `woof_e3sm_gotm_surface = 'zero'`,
  `woof_e3sm_gotm_length = 'layer'`, `woof_e3sm_gotm_length_search = 'energy'` and
  `woof_e3sm_filter_btr_tend = 'column'`.
- MALI: `woof_sgh_init_mask`, `woof_enthalpy_advection_units`,
  `woof_simple_velocity_bed` and `woof_analysis_empty` at `'corrected'`,
  and `woof_statistics_extrema = 'ice'`.
- MPAS-Seaice column (`woof_v842_corrections` names):
  `set_sfcflux_order`, `ice_velocity_at_cell`,
  `ccsm3_absorbed_solar_layers`, `dedd_zero_volume_ice`,
  `zbgc_c2n_proteins`, `bgc_inactive_diagnostics`, `zsal_solve`,
  `bgc_snow_new_category`, `subcycle_snow_ice_tracers`, `zap_snow_area`,
  `zaero_snow_scavenging`, `shortwave_bio_grid`, `total_chlorophyll`,
  `shortwave_category_stop`, `lateral_melt_heat` and
  `algae_without_nitrate`.
- MPAS-Seaice velocity solver set-up (the time step's
  `basis_corrections` / `weak_corrections` names): `planar_metric_terms`
  and `periodic_local_coords` (variational basis; planar or periodic mesh only) and `weak_ridge_delta` (weak stress divergence).

`woof_kpp_surface_flux_time_level` (MPAS-Ocean, `config_use_cvmix_kpp`;
finding FQ14) is `'current'` in correct mode: KPP's non-local surface fluxes
read the active tracers at the current time level. v8.4.2's
`ocn_compute_KPP_input_fields` reads time level 1 whatever the current level
is (`'level1'`, exact mode); the E3SM lane reads the key in the same way.
`config_use_cvmix_kpp` with `config_use_cvmix`
off is refused by name: v8.4.2 silently ignores KPP there.

`woof_e3sm_outside_columns` (E3SM ocean lane) is `'fill'` in correct mode.
E3SM's start-up fills the velocity below both cells of an edge with -1e34, and
its vorticity reads that where the sea bed steps down. A `split_explicit` or
`split_implicit` restart, and any `RK4` run, then gives NaN velocities (or the
solver stops); the AB2 step and a split cold start clear the fill themselves.
`'fill'` sets values of 1e30 or more in magnitude (infinities too) below both
cells to zero once, after the integrator's init, warns with their number and
records it in `pools["_outside_columns"]`. A start that ran before without NaN
gives the same words in the water. `'given'` (exact mode) reads the pools as E3SM does,
NaN included. `'zero'` (never a default, and without a count) sets the
velocity below an edge's shallower cell, the thickness below each cell's bottom
level, and the thickness and wind stress in row nCells+1, to zero
before every step; E3SM reads those too, so it changes a run whose input holds
anything else there. In correct mode a velocity that is not finite, or
of 1e30 or more, is refused by name, never cleared, where both cells of the
edge have water. Where only one has, it is refused where the start reads it:
in a `split_explicit` or `split_implicit` restart and in `RK4`, and on the
outermost halo's edges, which a `split_implicit` cold start does not clear
(with `config_filter_btr_mode` it takes `normalBaroclinicVelocity` there, which
is checked instead). `'zero'`, an AB2 restart and any other cold start's edges
set it to zero unread, except that a cold start
without `config_filter_btr_mode` reads, and refuses, the first level of an edge
whose cells share no wet level. A NaN below both cells is refused where the
step reads it.

The MPAS-Ocean tracer packages (`config_use_<group>_*`, for the active and
debug tracers) carry two: `woof_exponential_decay` is `'rate'` in correct
mode, the decay tendency `-h * tracer * rate`; v8.4.2's
`ocn_tracer_exponential_decay_compute` takes `exp(-rate)` of the rate in
s^-1 (`'v842'`, exact mode). `woof_ideal_age_mask` is `'surface'`: the
ideal-age mask resets the top layer only, as the Registry describes it;
v8.4.2 multiplies the mask into every level of the column (`'v842'`).
The E3SM lane reads `woof_exponential_decay` for its active tracers in the
same way. It has no use for `woof_ideal_age_mask`: E3SM's own code already
resets the top layer only.
The `woof hex ocean run` door admits the active tracers' surface and
interior restoring and their surface bulk forcing
(`config_use_activeTracers_surface_bulk_forcing`: the evaporation, sea-ice
and land-ice fluxes from the `forcing_data` stream); the other tracer
groups' packages stay refused there.
Under `config_use_surface_salinity_monthly_restoring` the salinity's
`activeTracersSurfaceRestoringValue` is the clipped climatology-less-SSS
difference `ocn_get_surfaceSalinityData` fills (MPAS's monthly forcing
reader, not ported): the caller passes it.

The del4 tensor horizontal mixing (`config_use_mom_del4_tensor`) carries
`woof_del4_tensor_viscosity`, `'corrected'` in correct mode: the del4 tensor
adds nothing to the diagnostic `viscosity`, as the plain del4 does not.
v8.4.2's `ocn_vel_hmix_del4_tensor_tend` adds `config_mom_del4_tensor *
meshScalingDel4` (m^4/s) into the viscosity (m^2/s) at every level of every
edge, land levels included (`'v842'`, exact mode). No tendency reads
`viscosity`; only the field written out differs.

The E3SM ocean lane's land-ice fluxes read `woof_land_ice_hj_transfer_velocity`
and `woof_land_ice_isomip_freezing_salinity` too, since E3SM v3.2.0 carries both
lines. In exact mode E3SM's ISOMIP freezing point is near 0 °C at any salinity.
E3SM can run the heat conduction option, so `woof_land_ice_hj99_advdiff` does
not apply there. With that option the lane reads one word a step back from the
GPU, to stop where E3SM stops. Correct mode refuses subglacial runoff without
`config_use_bulk_thickness_flux`, and its prescribed temperature or salinity
without the active tracers' bulk forcing, where E3SM ignores them. In both modes
KPP sees the runoff as E3SM's does: its thickness flux times the salinity it
meets, not the runoff's own temperature and salinity.

The land-ice fluxes (`config_land_ice_flux_formulation = 'HollandJenkins'`,
`config_land_ice_flux_useHollandJenkinsAdvDiff`) carry two.
`woof_land_ice_hj_transfer_velocity` is `'friction_velocity'` in correct
mode: the heat and salt transfer velocities are `u* / (Gamma_turb +
Gamma_mole)`, Holland and Jenkins (1999) eq. 14. v8.4.2's
`ocn_compute_land_ice_flux_input_fields` leaves out `u*` and writes
`1 / (Gamma_turb + Gamma_mole)` (`'v842'`, exact mode); E3SM v3.2.0 has the
same line. `woof_land_ice_hj99_advdiff` is `'run'` in correct mode: the
Holland and Jenkins (1999) advection-diffusion fluxes (standalone, with the
Jenkins or HollandJenkins formulation) solve the interface for the melt and
the freeze. v8.4.2 cannot run the option: its `ocn_surface_land_ice_fluxes_build_arrays`
looks up three scratch fields (`freezeFreshwaterFluxScratch`,
`freezeHeatFluxScratch`, `freezeIceHeatFluxScratch`) under names the
Registry does not declare and dereferences the null pointer. In exact mode
(`'refuse'`) the option is refused by name; the run needs the ice's
`landIceSurfaceTemperature`. A non-positive interface salinity stops the
run, as v8.4.2's `MPAS_LOG_CRIT` does.

The globalStats analysis member (`config_AM_globalStats_enable`) carries
one. `woof_global_stats_land_ice_area` is `'zero'` in correct mode: with the
land-ice fluxes on (`config_land_ice_flux_mode = 'standalone'` or
`'coupled'`) and no floating land ice, the land-ice fields' averages and rms
are 0. v8.4.2 divides their sums by the zero floating area and writes NaN
(`'v842'`, exact mode). Every other globalStats word is the same in both
modes.

The layerVolumeWeightedAverage analysis member
(`config_AM_layerVolumeWeightedAverage_enable`) carries one.
`woof_layer_volume_max` is `'max'` in correct mode: each region's volume
maxima (`maxVolume*`) are the maximum of its layer maxima. v8.4.2 takes the
maximum of the layer minima (`'v842'`, exact mode). Every other word is the
same in both modes.

The diagnostic solve carries one more. `woof_surface_velocity_edges` is
`'all'` in correct mode: `normalVelocitySurfaceLayer` is the top level's
`normalVelocity` on every edge (with KPP, its surface-layer average then
rewrites the owned edges, as in v8.4.2). v8.4.2
sets `nEdges` from `nCellsArray` just above the copy, so it copies only the
first nCells edges in MPAS's block-local order (`nEdgesArray(2)` after APVM),
and the rest keep whatever words they held (`'v842'`, exact mode). This
changes the default `normalVelocitySurfaceLayer` output of `woof hex ocean
run` from v8.4.2's; every other word is the same in both modes.

The mixedLayerDepths analysis member (`config_AM_mixedLayerDepths_enable`)
carries two. `woof_mld_density_gradient_fallback` is `'gradient'` in correct
mode: a column whose smoothed density gradient never reaches
`config_AM_mixedLayerDepths_den_gradient_threshold` gets `dGradMLD` at zTop
of its largest gradient, as the temperature path does. v8.4.2 takes `maxloc`
of its level-index column, always the deepest level filled (`'v842'`, exact
mode). `config_AM_mixedLayerDepths_interp_method` other than 1, 2 or 3 is
refused (v8.4.2 reads an unset flag). `woof_mld_quadratic_endpoints` is
`'endpoints'` in correct mode: the quadratic interpolation
(`config_AM_mixedLayerDepths_interp_method = 2`) passes through both
bracketing points with the slope at the first. v8.4.2 builds its inverse for
the right-hand side (y1, y0, slope) but fills it (y0, y1, slope), so its curve
takes the second point's value at the first and the reverse (`'v842'`, exact
mode); the cubic fills it in the inverse's order.

The highFrequencyOutput analysis member
(`config_AM_highFrequencyOutput_enable`) carries four; `'v842'` (exact mode)
keeps each. `woof_hf_level_search` is `'grid'` in correct mode: a depth (100,
250, 700 or 2000 m) that the reference grid does not reach takes the deepest
level. v8.4.2 takes level 1 there, so on a 1000 m grid its averages from
2000 m to the bottom take in every level from the second down, and those from
700 to 2000 m only one level. `woof_hf_layer_average_weight` is `'layer'`: the
100 to 250 m tracer average weights its first level by that level's own
thickness, not by the one above. `woof_hf_dry_edge_velocity` is `'zero'`:
a velocity picked below an edge's sea floor is 0, as after any step; v8.4.2
holds -1e34 there at a cold start and sums it into the startup record's
rotated and cell-mean velocities (NaN in single precision).
`woof_hf_transport_divergence` is
`'computed'`: `divergenceTransportVelAt250m` holds the divergence of the
transport velocity; v8.4.2 writes this field and never computes it (0).

The timeSeriesStatsCustom analysis member
(`config_AM_timeSeriesStatsCustom_enable`) carries three.
`woof_time_series_stats_first_window` is `'reset'` in correct mode: a cold
start's first window of each buffer starts at its first sample. v8.4.2 starts
each buffer as a copy of its field right after the input read and does not
reset it for a window open at the start, so min, max, sum and sos also take
in the input's words (or the Registry default of a field the input does not
hold), which the counter does not count (`'v842'`, exact mode; avg is
unaffected but for the sign of a zero). `woof_time_series_stats_duration_truncation`
is `'duration'` in correct mode: a duration interval longer than its repeat
interval is truncated to it, as the member's warning says. v8.4.2 sets the
repeat interval to the reset interval instead (`'v842'`, exact mode).
`woof_time_series_stats_reset_xtime_end` is `'end'` in correct mode: a
window's first sample sets `xtime_end` as well as `xtime_start`. v8.4.2 leaves
the previous window's `xtime_end` (blank for the first) until the second
sample (`'v842'`, exact mode). The member's restart stream must be `'none'`;
months or years in its intervals, a var_struct or nested stream in its output
stream, a port restart and the Daily, Monthly and Climatology instances are
refused.

The E3SM v3.2.0 ocean lane (`woof.hex.mpas_ocean_e3sm`, the
split-explicit step) carries seven corrections. `woof_e3sm_framework_constants`,
`'r8'` in correct mode: the framework constants `gravity`, `pii`, `omega`
and `rv` take their literals at double precision. E3SM's `mpas_constants.F`
writes them without a kind suffix, so gfortran reads binary32 words and
widens them (`gravity` is 9.806159973144531; `'e3sm'`, exact mode). v8.4.2
spells them `_RKIND`. `woof_e3sm_ri_unset_levels`, `'fill'` in correct
mode: a level of `RiTopOfCell` no edge reaches (the top interface) keeps
its fill value 100; E3SM divides it by the empty norm 1e-12 and writes 1e14
(`'e3sm'`). `woof_e3sm_vmix_bottom_interface`, `'zero'` in correct mode:
`ocn_vmix_coefs` zeroes the bottom interface (level `nVertLevels+1`) of
`vertViscTopOfEdge` and `vertDiffTopOfCell` with the rest, as v8.4.2 does;
E3SM's loops stop at `nVertLevels` and leave the previous value there
(`'keep'`). Neither solve reads that level.
`woof_e3sm_eddy_mld_reference`, `'column'` in correct mode (the fixed-depth
mixed layer depth, `config_eddyMLD_use_old = .false.`): a column shallower
than `config_eddyMLD_reference_depth` has no reference level, so its mixed
layer is the whole column; E3SM keeps the previous column's reference
level and density (`'carry'`, and the run is refused when no earlier
column has one: E3SM reads an uninitialised value there).
`woof_e3sm_ab2_filtered_thickness`, `'filtered'` in correct mode
(`config_use_freq_filtered_thickness` with `'split_explicit_ab2'`): the
thickness AB2 recomputes at the end of a step takes the high-frequency
thickness, as the tracers' vertical transport did; E3SM leaves it out there
(`'e3sm'`), so the tracers are divided by a thickness their transport did
not have. With `config_vel_correction` (the default) a uniform tracer then
stays, below the surface layer, as uniform as it does without the filter.
`woof_e3sm_redi_short_edges`, `'column'` in correct mode
(`config_use_Redi`): an edge whose two cells share only one level, or none,
carries only the slope triads inside the two columns, and on a one-level
edge only when both columns have the diagonal terms
(`config_Redi_min_layers_diag_terms`), so that tracer is conserved. E3SM's
Redi tendency reads level 0 or below the bottom there, so exact mode refuses
(`'refuse'`) an edge without a level, a one-level edge at a column with
diagonal terms, and a one-level mesh.
`woof_e3sm_redi_one_level_edges`, `'once'` in correct mode
(`config_use_Redi`): an edge with one level gets the along-layer flux
(term 1) once. E3SM's top-level and bottom-level code both add it there
(`'twice'`), which doubles the diffusivity on those edges alone. The lane's
tracer advection refuses one-level columns through the first halo, so today only
runs with `config_disable_tr_adv`, or with a one-level cell beyond that halo,
have such edges.
`woof_e3sm_frazil_skipped_columns`, `'carry'` in correct mode
(`config_use_frazil_ice_formation`): a column the frazil routine skips (too
warm, or masked) keeps its accumulated frazil mass and salinity and has no
frazil freshwater flux; every open-ocean column keeps its under-ice frazil
mass and has no such flux either. E3SM (`'e3sm'`) does not write the new time level
there, so the ice of two steps before comes back, and a coupler could be given
it twice. MPAS v8.4.2's own frazil skips columns the same way; this correction
does not reach it.
`woof_e3sm_frazil_melt_heat`, `'close'` in correct mode
(`config_use_frazil_ice_formation`): frazil that rises and melts again in its
column takes back the latent heat its formation gave, and no more. E3SM
(`'e3sm'`) also adds the melted water at its freezing point (about -1.9 C),
though no term took that heat out when the ice formed, so the ocean cools by
heat nothing receives: 0.3 to 0.5 % of the latent heat of the ice formed in the
test cases, and up to 0.002 C in one layer in a 120 s step. The heat a coupler
hands the sea ice is the latent heat alone, in E3SM too, so nothing else closes
it. The budget closes at the ocean's own specific heat
(`config_specific_heat_sea_water`, 3985 by default); the coupler's is 3996, so a
coupled budget is off by 0.28 % of the latent heat unless that option is 3996.
MPAS v8.4.2 has no such term.
`woof_e3sm_tidal_reference_day`, `'calendar'` in correct mode
(`config_use_tidal_potential_forcing`): the tides' phases are those of
`config_tidal_potential_reference_time`. E3SM (`'e3sm'`) adds one to a day of
the year that starts at 1 already, so its Moon and Sun are a day ahead: the
main lunar tide (M2) is 24.4 degrees, about 50 minutes, out of phase.
`woof_e3sm_tidal_ssh`, `'once'` in correct mode (the potential with
'split_implicit', or with a 'direct' tidal boundary): the tide acts once, as a
gradient. E3SM's split-implicit step (`'e3sm'`) takes the tide out of the sea
surface height itself, again in the second iteration, and out of the water
column; in the test case its barotropic velocity answers the tide about a
fifth more strongly than split-explicit's, and `'once'` agrees with it.
`woof_e3sm_tidal_source_tracers`, `'carry'` in correct mode
(`config_tidal_forcing_type = 'thickness_source'`): the boundary's water comes
and goes with its layer's temperature, salinity and other active tracers.
E3SM's has none, so it is fresh and at 0 C.
`woof_e3sm_wave_drag_depth`, `'column'` in correct mode
(`config_use_topographic_wave_drag`): the drag's cut-off depth, and the 'ZAE'
scheme, take the water column's depth. E3SM takes the top layer's thickness,
so with its default cut-off of 500 m a layered ocean has no wave drag at all.
`woof_e3sm_pp_background`, `'keep'` in correct mode (PP shear mixing,
`config_cvmix_shear_mixing_scheme = 'PP'`): the shear mixing is added to the
background as it is. E3SM (`'e3sm'`) first takes the constant background out of
it, which it never had. That cancels the 'constant' background everywhere, and
beside 'BryanLewis' or 'latitude-dependent' it can leave a negative
diffusivity. With `'keep'` the diffusivity is larger by
`config_cvmix_background_diffusion` (1e-5 m2/s by default) and the viscosity by
`config_cvmix_background_viscosity` (1e-4), below the boundary layer. In the
test cases one 120 s step then differs from E3SM's by up to 1.8e-4 C and
2.7e-5 m/s.
`woof_e3sm_langmuir_calm`, `'no waves'` in correct mode
(`config_cvmix_kpp_use_theory_wave` with 'LF17' or 'RWHGK16' entrainment, or
`config_cvmix_kpp_use_active_wave`): a
cell whose friction velocity is zero has no Langmuir turbulence, as E3SM's own
enhancement factor has it. In E3SM (`'e3sm'`) the Langmuir number is zero
there, so the bulk Richardson number is not a number and the boundary layer
reaches the bottom of the column; with a wave model's waves the enhancement
factor there is infinite, and so is the diffusivity with a Langmuir mixing or
'LWF16' entrainment option on. Only such cells change, and their neighbours
where the boundary layer is smoothed; with both options 'NONE' only the
Langmuir number written out does.
`woof_e3sm_gotm_redi`, `'keep'` in correct mode (`config_use_gotm` with
`config_use_Redi`): Redi's implicit vertical term is added to GOTM's
diffusivity. E3SM (`'lost'`) adds it first, and GOTM then starts from zero, so
Redi's vertical flux is missing.
`woof_e3sm_gotm_surface`, `'zero'` in correct mode (`config_use_gotm` with
`turb_method = 3`): the mixing coefficients at the surface itself are zero.
E3SM (`'module'`) writes those of another column, the last deeper one GOTM ran.
No solve reads them; only the output changes.
`woof_e3sm_gotm_length`, `'layer'` in correct mode (`config_use_gotm` with
`len_scale_method = 6`, Bougeault and Andre): how far a parcel can rise is where
its energy is used up inside a layer, and never negative. E3SM (`'negative'`)
leaves out that layer's own thickness, so where it is thicker than the ones the
parcel crossed before it the distance can be negative and the length not a
number, which then spreads through the column. (At the lowest interface, where
the length is zero in every other column, E3SM's is then very large; `'layer'`
alone gives zero there.) Only interfaces where that distance is zero or negative change; a
grid whose layers never thicken towards the surface has none.
`woof_e3sm_gotm_length_search`, `'energy'` in correct mode (the same method):
the distances a parcel can rise and sink both end where its energy is used up.
E3SM's (`'gotm'`, GOTM's own) have two more faults. A rise leaves out the layer
it ends in, so it is short by that layer's thickness even where it stays
positive. The search downwards has the wrong sign and starts one layer too low:
in stable water it runs almost to the bottom, and at the lowest interface the
length is zero and the dissipation infinite. `'energy'` includes what `'layer'`
does. One rule of GOTM's stays, in both directions: a parcel that reaches the
last layer, at the surface or the bottom, takes it whole, even if its energy
ends inside it. How much the length changes depends on GOTM's length limit (`length_lim`,
off by default). In the test's stable synthetic columns (134 interfaces whose
length was not zero):
- limit on: none of the 134 changes, because the limit sets the length;
- limit off: the new length is 2 to 25 % of E3SM's (5th to 95th percentile),
  median 7 %.

The 40 interfaces whose length was zero get a positive one. In a column mixed
by a constant wind for 30 h (Kato and Phillips' experiment, 1 m layers) with the
limit off, the length 10 m down falls from 33 m to 9 m and the density step at
the base of the mixed layer rises from 62 m to 56 m. The experiment's fit gives
34.5 m, so this closure still mixes too deep there; k-epsilon gives 34 m. With
the limit on, that depth does not change.
`config_use_gotm` needs the add-on `optional/gotm` and `WOOF_ENABLE_GOTM=1`.
It is under the GNU GPL: the combined program is subject to the GPL if you pass
it on to others.
`woof_e3sm_filter_btr_tend`, `'column'` in correct mode
(`config_filter_btr_mode` with `'RK4'`): the velocity tendency loses its
thickness-weighted mean over the whole column. E3SM's sums start at the
bottom level and go on from the second (`'e3sm'`), so the top level is left
out, the bottom one counts twice and a barotropic part remains.

An MPAS-Seaice correction named to a stage that does not run its routine
(`total_chlorophyll` to the shortwave, a basis correction to an init that
keeps the input basis) is refused by name; the stages and the corrections
each runs are `column_v842.CORRECTIONS_BY_STAGE`. The umbrella's corrections
are not named, so they are never refused.

`mynn_sfclay_psih_zolzt` (default `true`; finding FQ3) is a correction to the
MYNN surface layer's 2 m and 10 m diagnostics (`sf_sfclay_physics = 5`,
`mynn_sfclay_variant = "wrf_461"`), per domain on the same terms. WRF's
`module_sf_mynn.F` integrates that heat profile from `z0/L` while its log
term starts at `zt`; with `true` it starts at `zt/L`. Off, and in exact
mode, the arithmetic is WRF's word for word.

`obstacle_opt` (default `0`) resolves buildings and other obstacles on an
LES or other high-resolution domain. It is woof's own option, not a WRF
one, and it is per domain because buildings belong to one grid.
`obstacle_opt = 1` reads `obstacle_file`, a `woof-buildings.v1` product
made on that domain's own mass grid (see [BUILDINGS.md](BUILDINGS.md)), and
represents the buildings as porous immersed obstacles. A layer at least
`obstacle_solid_fraction` (default `0.5`) full of building is solid, and
momentum on its faces is relaxed to zero at `obstacle_relax_factor`/`dt`
(default `10`). Partly built layers get canopy form drag with coefficient
`obstacle_drag_coefficient` (default `0.4`, BEP's). Open faces beside or
above a wall get log-law wall stress with roughness `obstacle_wall_z0` m
(default `0.01`). The option is refused without a file, with a file and
`obstacle_opt = 0`, above 500 m grid spacing (use `sf_urban_physics`
there), on the global grid, and in a moving frame (`umove`, `vmove`). With `obstacle_opt = 0`, or a product
with no buildings, no obstacle code runs.

`obstacle_opt = 2` is `1` plus chem kept out of the buildings. At the end
of every chem step, each solid cell's chem goes back to the open cells
beside it (west, east, south, north, above, below), all with the same
mixing-ratio increment. A cell with no open neighbour, inside a block,
sends its chem to the roof air above it. The move conserves mass; its
float32 rounding goes to the chem ledger's `transport` bucket. Emissions
that land under a footprint, and tracer that sub-grid diffusion carries
through a wall, therefore end up in the street or roof air. The option
needs `chem_sets`, and it masks transported chem rows only, not
prescribed rows, theta, moisture or TKE. A block's whole interior goes
into the single roof cell above each of its columns, so after the first
step that cell can hold several layers' worth of chem. Start runs with clean
air inside the buildings if a chemistry scheme is sensitive to spikes. A building that reaches the model top is refused. The code is
`woof/core/obstacle_scalars.py`; the synthetic street-canyon check is
`woof.verify.cases.obstacle_canyon.run_tracer`.

Chem with no PBL scheme (`bl_pbl_physics = 0`) runs under the LES closure
(`diff_opt = 2`, `km_opt = 2` or `3`). There, the dycore's sub-grid
diffusion mixes chem in the vertical, and `mixing.vertmx` keeps WRF's
behaviour with no PBL scheme: `exch_h` is zero, so its diffusivity is the
1e-6 m2 s-1 floor and it applies deposition at the ground
(`dry_dep_driver.F:714`). Without a PBL scheme and outside that closure,
sets that list `mixing.vertmx` are still refused.

`obstacle_heat_opt` (default `0`, woof's own, per domain) lets those
obstacles exchange sensible heat with the air. With `obstacle_heat_opt = 1`
every resolved facade is held at `obstacle_wall_temperature` K and every
resolved roof at `obstacle_roof_temperature` K (each in 150 to 400, set
only with the option). The fluxes are WRF BEP+BEM's: `flux_wall` (McAdams
coefficient) on facades, `flux_flat` (Louis) on roofs, added to the theta
tendency of the air cell beside each surface. The option needs
`obstacle_opt = 1` or `2`, and a temperature without it is refused. Off, or with
no buildings, no heat code runs. See [BUILDINGS.md](BUILDINGS.md).

`obstacle_heat_opt = 2` (correct mode only; exact mode refuses it by name)
gives every resolved facade and roof a live temperature: a skin and a
four-layer slab per surface, the Louis wall function on the air side and
conduction to indoor air at `obstacle_indoor_temperature` K (150 to 400,
required). The two surface temperatures above are the slabs' start.
`obstacle_wall_material` and `obstacle_roof_material` name the facades' and
roofs' material (`concrete`, the default, `brick`, `stone`, `asphalt` or
`wood`). These three keys are refused without option 2. The facets absorb
the radiation driver's direct and diffuse shortwave (SWDDIR, SWDDIF), with
obstacle shadows and sky view factors. See
[BUILDINGS.md](BUILDINGS.md).

`obstacle_diffusion_opt` (default `0`, woof's own, per domain) closes the
LES closure's sub-grid scalar fluxes (theta, moisture, TKE, chem) at every
face of a solid obstacle cell, horizontal and vertical. It needs
`obstacle_opt = 1` or `2` under `diff_opt = 2`, `km_opt = 2` or `3` and
`bl_pbl_physics = 0`. Off, or with no solid cell, nothing changes. See
[BUILDINGS.md](BUILDINGS.md).
`urban_scale_opt` (default `0`, woof's own, per domain) gives each domain's
buildings to exactly one scheme per column, so nothing is counted twice when
`sf_urban_physics` runs on a tree with LES nests. It needs
`sf_urban_physics = 1`, `2` or `3`. The values are:

- `1` is the per-domain rule. A domain whose larger spacing is above
  `urban_scale_dx_m` (default 500 m, at most 500, set only with option 1)
  must name its product in `urban_param_file` and run no obstacles. A
  domain at or below it must run `obstacle_opt = 1` or `2` with
  `obstacle_file` and no `urban_param_file`, and the canopy scheme gets
  `FRC_URB2D = 0` on every column where that product has a building.
- `2` runs the two halves of one grey-zone split (`woof buildings
  --split-resolved`): the resolved product in `obstacle_file` and the
  sub-grid product in `urban_param_file`. Their pair id must match. Columns
  whose buildings are all resolved get `FRC_URB2D = 0`, and the rest keep
  their sub-grid buildings.

Off, no new code runs. See [BUILDINGS.md](BUILDINGS.md).

`nest_loglaw_fill` (default `0`, woof's own, set on a nest) shares the
parent's first layer among the child's finer layers inside it by the log
law at the child's lateral faces: the u and v the parent hands the
boundaries keep the interpolated flux through those layers, split by each
layer's mean of `ln(1 + z/nest_loglaw_z0)` (`nest_loglaw_z0` in m, default
`0.1`, set only with the option). It needs a nested domain on its own
`eta_levels` with at least two layers below the parent's first full level.
See [LES.md](LES.md).

The eleven numerics from `diff_6th_slopeopt` through `tke_budget` are
per domain because WRF declares every one of them `max_domains` and the
split here had drifted from that: `diff_6th_opt` and `diff_6th_factor`
were per domain while `diff_6th_slopeopt` and `diff_6th_thresh` -- the
same filter -- were not, and `epssm` was while `emdiv` and `smdiv` were
not. A tree can now damp or filter the nest that needs it without
moving its parent, which a refinement tree needs: the relaxation sponge
is 40 km wide on a 10 km root and 2.7 km on a 667 m nest at the same
cell count. Geometry (`dx`, `dy`, `ztop`, `grid_id`, `nested`,
`specified`) stays tree-wide because the domain tree authors it, and so
do two of the scheme selectors WRF also scopes `max_domains` --
`sf_surface_physics` and the `bl_mynn_*` block: a tree whose domains ran
different land-surface or MYNN closures cannot be compared across its
own boundary, and two-way feedback already requires one microphysics
tree-wide. The radiation selectors are not among them; the radiation
row below says why.

The nine adaptive-time-step keys from `target_cfl` to
`min_time_step_den` are per domain because each domain runs its own
controller (see `docs/ADAPTIVE-TIMESTEP.md`). Note that a clamp is an
absolute number of seconds while a nest's step is a fraction of the
root's, so a `min_time_step` written once in `[shared]` reaches every
domain unchanged and can sit ABOVE the step it was meant to protect on
an inner nest. Set the clamps per domain on a refinement tree.
A fixed-step experiment can set `time_step_sound` in each `[[domain]]`.
A namelist import gives each domain the count wrf.exe runs on it. For
example, `time_step_sound = 4, 6` gives the parent four acoustic substeps
and the child six. A zero, or a domain the list does not name, takes WRF's
fixed-step rule for that grid, `max(2 * (INT(300 * dt / dx - 0.01) + 1), 4)`
(seconds and metres; no map factor). Explicit counts must be positive and
even. `--domain-sound-steps` no longer changes anything. An adaptive
clock still chooses its count at each step.

`min_time_step_sound` is per domain because the ground that needs it is:
the steep-terrain rules set it on the domains whose substep count they
raise and leave every other domain at WRF's derived count.

`sase_flux_diag` and `hmix_k_diag` are output-only diagnostics, and
they are per domain for the same reason: their cost scales with the
grid, so a tree can carry them on the domain whose mixing or subgrid
flux is being read and leave them off the rest.  The turbulence row
(`km_opt` through `tke_upper_bound`) and the PBL/surface selectors are
per domain because that is what makes a PBL parent able to carry a
PBL-off LES child (see `docs/public/LES.md`).  The four
`inflow_perturbation*` keys seed an LES nest child's inflow turbulence
transition (default off; deterministic, seeded, and gated
byte-identical to a build without the mechanism when off); they are
per domain because the mechanism is per nest edge â€” it perturbs one
child's parent-forced boundary tables â€” and, like per-domain
`isfflx`, they have no WRF namelist spelling, so a config using them
cannot round-trip to a namelist.  `inflow_perturbation = true` needs a
parent that runs a PBL scheme: the perturbation's depth is the parent's
diagnosed PBLH, so a child under a `bl_pbl_physics = 0` parent is
refused at load, by name, with the domain to change.  That is the
mesoscale-to-LES edge and only that edge â€” a PBL-off parent is itself
LES, and its resolved eddies already are the child's inflow turbulence.
The ten `box_perturbation*` keys are the other seeding, per domain for
the same reason: random theta forcing in boxes inside the child's faces
(`"source"` through the theta tendency, `"direct"` into theta; default
`"off"`).  A child takes one seeding or the other, not both.  With
`box_perturbation_depth = 0` the depth is the parent's PBLH and the same
PBL-parent rule applies; a positive depth (m) needs no parent PBL.  See
FORK.md, "Box perturbation of LES nest faces".

Only `woof domain`'s own emission and hand-written TOML reach some of
them, so the list is stated here rather than left to be discovered. A
`[[domain]]` table carrying any other key is **refused** naming the
key, not accepted and not silently dropped: a config that appeared to
ask for it while the `[shared]` value ran on every nest would be a
wrong answer reported as a success. Put them in `[shared]`.
`bl_pbl_physics` takes every scheme per domain, SASE (900) included.

| TOML key | WRF equivalent | default | allowed | note |
|---|---|---|---|---|
| `time_step_sound` | `time_step_sound` | 4 | even, > 0 | WRF 0 selects the automatic count, typically 4. See above. A domain whose terrain is steeper than four substeps were measured stable on (a slope of 0.70 in any direction at `epssm` 0.5, lower at smaller `epssm`) runs 6 and the run says so; a larger value is never lowered (`woof/acoustic_adaptation.py`). Under the adaptive clock the count follows the step, and the 6 is held as `min_time_step_sound` |
| `min_time_step_sound` | -- (WOOF-ArWen) | 0 | even, >= 0, per domain | under the adaptive clock, the fewest acoustic substeps per step: the count the clock derives from its step (WRF's `time_step_sound = 0` rule, 4 at any step under about 3.3 s at 1 km) is raised to this. 0 keeps WRF's count. The steep-terrain rules set it on each adaptive domain whose count they raise. Nothing reads it under a fixed clock |
| `terrain_clock` | -- (WOOF-ArWen) | `"local_face"` | `"local_face"`, `"measured"`, `"pinned"` | whether the measured terrain rules may rewrite the clock at launch. `"local_face"` (the default from 2.8.8; `"measured"` before): the terrain clock reads every terrain face with the crest and crest-level wind around it (`woof/terrain_clock_local.py`) and holds the domain to the least of them, never worse than `"measured"`: where that reading finds no measured step or would run a shorter first or longest step, the domain takes the `"measured"` decision and the receipt's `never_worse` entry says so. A checkpoint written under `"measured"` resumes only under `"measured"`. `"measured"`: the terrain clock (`woof/terrain_clock.py`) divides the step, raises the substep count or caps an adaptive step where its map saw a longer step stop under the domain's slope, crest and crest-level wind, and the steep-ground rule (`woof/acoustic_adaptation.py`) raises four substeps to six where its map says four fail. `"pinned"`: these launch rules preserve the configured clock; `time_step` and `time_step_sound` integrate exactly as written with `use_adaptive_time_step = false`, while a selected adaptive controller still updates its live clock, and the longer step `woof domain` writes for HRRR starts is held to what the map holds, never under WRF's 8 s per km; both rules still read the domain and write what they would have done into the run's `terrain_clock` and `acoustic_substeps` receipts (`clock = "pinned"`, an `advice` entry with `applied = false`) and print it, but apply nothing. The off-centering floor (a chosen `epssm` the map holds no count at) is refused either way. Pinned is what an operational WRF namelist means by its clock; the maps were measured on generated ridges, never on an operational grid, so there their verdict is advice and the run's own stability evidence is the referee. From 2.8.9 a WRF folder or namelist pair on a fixed step imports as `"pinned"`: it runs the `time_step_sound` the namelist names, or the count WRF's `solve_em.F` derives for 0, as wrf.exe does; an adaptive namelist, or one whose `! gpuwm-physics-selectors-v1:` comment states `terrain_clock`, keeps the terrain clock |
| `epssm` | `epssm` | 0.1 | per-domain | acoustic off-centering; scalar namelist assignment changes d01 only (Registry tail keeps 0.1), preserved per-domain |
| `smdiv` | `smdiv` | 0.1 | finite | 3-D divergence damping |
| `emdiv` | `emdiv` | 0.0 (WOOF-ArWen legacy) | finite | WRF Registry default 0.01 is emitted explicitly on import |
| `km_opt` | `km_opt` | 1 | 1 (constant K), 2 (1.5-order prognostic TKE), 3 (3-D Smagorinsky), 4 (2-D Smagorinsky), 5 (SMS-3DTKE, experimental), 0 (no operator -- with `bl_pbl_physics = 900`, or with `km_opt_zero_acknowledgement`) | `diff_opt=2` form implied; WRF -1 must-set honored: omission refuses. **2 and 3 are the LES closures and carry extra conditions:** `km_opt=2` is admitted only with `bl_pbl_physics=0`; on a nest child it cold-starts its own TKE whatever the parent runs, and under a `km_opt=2` parent the load warns that the tree is not yet verified (see `woof/experiment.py`). `km_opt=3` has no nest restriction. `km_opt=5` needs `diff_opt=2` and `bl_pbl_physics=0`, as in WRF; see [SMS-3DTKE](../wrf-km5.md). See `docs/public/LES.md` With no PBL scheme, 4 mixes the wind horizontally only; WRF also mixes it vertically with the horizontal coefficient, which is unstable at kilometre spacings, and WOOF-ArWen does so only under strict numerics or `physics.mode = "exact"` |
| `km_opt_zero_acknowledgement` | (none) | `""` | the exact id `no-horizontal-mixing-operator-v1` | admits `km_opt = 0` with a PBL scheme that produces no horizontal mixing of its own -- i.e. a run with NO horizontal mixing operator, WRF's `diff_opt = 0`. Refused by default because that is what a mis-set switch looks like; the acknowledged path is the single-variable research control that varies the closure while holding the mixing at none. A literal id, not a boolean, so no stray `= true` reaches it. Refused where it would acknowledge nothing (`km_opt != 0`, or SASE, which supplies the producer). Not needed with `bl_pbl_physics = 900` |
| `hmix_k_diag` | (none) | false | bool, per domain | publishes the horizontal eddy viscosities the run's own producer used, under that producer's name: `XKMH`/`XKHH` for `km_opt = 4`, `SASE_KMH`/`SASE_KHH` for the SASE closure. Same units (m2 s-1), same mass grid, so the two are directly comparable. A run with no producer publishes neither pair -- an absent variable cannot be misread as a measured zero. Two extra (nz, ny, nx) planes per frame |
| `c_s` | `c_s` | 0.25 | > 0 | Smagorinsky constant (smag2d kernel); per-domain |
| `c_k` | `c_k` | 0.15 | > 0 | km_opt=2 TKE-closure constant, K = c_k sqrt(e) l; the WRF `em_les` reference namelist sets 0.10; per-domain |
| `mix_isotropic` | `mix_isotropic` | auto | 0, 1, `"auto"` | 0 = anisotropic mixing lengths, 1 = isotropic (dx dy dz)^(1/3); per-domain. Unset (or the string `"auto"`) lets the model choose: isotropic where `mix_upper_bound*(dz_max/dx)^2` exceeds 0.25 (announced at load and by `woof check`), the WRF-default anisotropic form otherwise. A written 0 is honoured everywhere, with a warning naming the instability and the measured ratio in the danger zone |
| `mix_upper_bound` | `mix_upper_bound` | 0.1 | > 0 | non-dimensional cap K <= mix_upper_bound len^2 / dt, applied per direction; per-domain. Under `km_opt` 2 and 3 with `diff_opt = 2` the horizontal cap also counts the terrain's slope, as K (1 + s^2 / 4), s a model level's rise per cell in layer depths; strict numerics keep WRF's cap, which leaves the slope out |
| `tke_upper_bound` | `tke_upper_bound` | 1000.0 | > 0 | km_opt=2 TKE ceiling in m2 s-2, `bound_tke` clamp; per-domain |
| `tke_heat_flux` | `tke_heat_flux` | 0.0 | finite | prescribed kinematic surface heat flux, K m s-1; consumed under `isfflx` 0 and 2 with the PBL off; per-domain |
| `tke_drag_coefficient` | `tke_drag_coefficient` | 0.0 | >= 0 | prescribed surface drag coefficient; consumed under `isfflx=0` with the PBL off; per-domain |
| `khdif`, `kvdif` | `khdif`, `kvdif` | 0.0 | >= 0 | km_opt=1 only; refused with open/specified boundaries |
| `diff_6th_opt` | `diff_6th_opt` | 0 | 0, 1, 2 | option 1 refused when moist (PD bypass) |
| `diff_6th_factor` | `diff_6th_factor` | 0.12 | per-domain | |
| `diff_6th_factor2` | `diff_6th_factor2` | unset | per-domain, NOAA WRFV3.9 only | declaring it selects `diff_6th_form = "noaa_wrf39"`; fork default 0.04 for an unassigned tail |
| `diff_6th_slopeopt` | `diff_6th_slopeopt` | 0 | 0, 1 | terrain-slope taper |
| `diff_6th_thresh` | `diff_6th_thresh` | 0.10 | > 0 | slope threshold, m/m |
| `damp_opt` | `damp_opt` | 0 | 0, 1, 3 | 3: implicit w damping; 1 (experimental in forecasts): WRF's diffusive layer, which raises the mixing coefficients toward the top (with `diff_opt` 1 and `km_opt` 2 or 4, or `diff_opt` 2 and any `km_opt` from 1 to 5; with `km_opt = 1` it runs even when `khdif` and `kvdif` are 0, as in WRF) |
| `zdamp` | `zdamp` | 5000.0 | m | |
| `dampcoef` | `dampcoef` | 0.2 | | |
| `w_damping`, `w_crit_cfl` | `w_damping`, `w_crit_cfl` | 0, 1.0 | 0, 1; > 0 | `w_crit_cfl` is where w-damping measures the excess vertical Courant number from, and with `zadvect_implicit = 1` where it starts (WRF suggests 2.0 there); without it damping starts at 1, so a value above 1 is refused there (it would push `w` along its own direction) |
| `zadvect_implicit` | `zadvect_implicit` | 0 | 0, 1 (a positive WRF value imports as 1) | WRF's implicit-explicit vertical advection on the last RK substep; refused with open boundaries. The default numerical generation is WRF v4.7.1, with two declared `w` boundary corrections: uncouple the lower boundary's momentum tendencies, and divide the upper boundary's geopotential change over dt by g. The lower correction prevents a column-mass-sized acceleration error. Fast numerics (the default) also corrects two WRF defects: `CALC_MUT_NEW`'s column-mass estimate moves with the acoustic step instead of against it, and the implicit solves keep every column's total of what they move on hybrid levels. Strict numerics keeps WRF's words for both |
| `zadvect_implicit_variant` | no namelist spelling | `"wrf_471"` | `"wrf_471"`, `"wrf_legacy"` | `[shared]` selects the WRF numerical generation. `wrf_legacy` ports the operational HRRR v4 `module_advect_em` current-mass solve and `WW_SPLIT` one-sided horizontal Courant allowance (alpha_max 1.0); `wrf_471` retains the newer `module_ieva_em` old/new-mass solve and mean-flow allowance (alpha_max 1.1). Both retain the declared lower-boundary unit correction. A namelist does not identify its source revision, so import preserves `wrf_471`; select `wrf_legacy` explicitly when matching the older source. Changing this value changes forecast answers and is refused on restart |
| `base_temp` | `base_temp` | 290.0 | K | base state; init-time only (see fixed table for `iso_temp`/lapse) |
| `hypsometric_opt` | `hypsometric_opt` | 1 (WOOF-ArWen legacy) | 1, 2 | WRF Registry default 2 emitted explicitly on import; WRF declares this key in **`&domains`**, as one scalar for the whole run (`Registry.EM_COMMON:2283`) -- a namelist that puts it in `&dynamics` is one `wrf.exe` cannot read, and the importer refuses it there by name |
| `h_sca_adv_order` | `h_sca_adv_order` | 2 (WOOF-ArWen legacy) | 0, 2, 3, 4, 5, 6 | WRF's horizontal order of scalars, theta, TKE and w (the vertical order is `v_sca_adv_order`); a config that names none keeps the legacy 2 in the geopotential equation and runs 5th order transport, and the importer writes WRF's Registry default 5. Order 0 does not run with a `*_adv_opt` of 1 or 2, as WRF's limited transports refuse it; 0, 3 and 4 take it |
| `v_sca_adv_order` | `v_sca_adv_order` | 3 | 2, 3, 4, 5, 6 | the vertical face-flux ladder of every scalar (theta, moisture, scalars, TKE) AND of w, which WRF's advect_w keys on the scalar order: 3 is WRF's vert_order 3 (2nd order one face in from the eta boundaries, flux3 between), 5 is WRF's vert_order 5 (2nd order one face in, flux3 two in, flux5 between), the operational HRRR value, which runs it with `zadvect_implicit = 1`; applies to the positive-definite limiter's high-order flux and to the explicit share under `zadvect_implicit`. Per domain (WRF max_domains). Checkpoints bind it; prepared bundles do not |
| `v_mom_adv_order` | `v_mom_adv_order` | 3 | 2, 3, 4, 5, 6 | the same ladder for u and v. Per domain |
| `h_mom_adv_order` | `h_mom_adv_order` | 5 | 0, 2, 3, 4, 5, 6 | WRF's horizontal order of u and v; another value is refused by name |
| `moist_adv_opt` | `moist_adv_opt` | 1 | 0, 1, 2, 3, 4 | 1 is the positive-definite limiter; 2 is WRF's monotonic transport (needs `h_sca_adv_order = 5`); 3 (experimental) is WRF's fifth-order WENO transport (`advect_scalar_weno`) and 4 (experimental) the same WENO fluxes through the positive-definite limiter (`advect_scalar_wenopd`), both on the last Runge-Kutta stage with WRF's own boundary ladder and whatever the configured orders; when either array asks for 3 or 4, theta also moves with WENO on that stage, as in WRF. Strict numerics forms their weights in double precision, as WRF does; the default forms them in single precision relative to the smoothest of the three stencils, so WRF's 1e-40 floor (below the smallest normal single-precision number) never turns a flat or nearly flat field into 0/0. Radiative-open domains run it with WRF's own open-edge terms. `GPUWM_OPEN_PD_FCT=1` (environment; experimental, off by default, refused under strict numerics) replaces limiter and edge terms there by one flux-corrected step whose faces, the open edges included, carry one flux for both their cells: no cell pays more than it holds and nothing is floored |
| `scalar_adv_opt` | `scalar_adv_opt` | 1 | 0, 1, 2, 3, 4 | the same choices as `moist_adv_opt` (3 and 4 experimental) for the number concentrations, volumes and aerosol. Per domain |
| `momentum_adv_opt` | `momentum_adv_opt` | 1 | 1, 3 | 1 is WRF's standard momentum transport; 3 is its fifth-order WENO for u, v and w on the last Runge-Kutta stage. **Fifth-order WENO everywhere** is `momentum_adv_opt = 3, moist_adv_opt = 4, scalar_adv_opt = 4` with `h_mom_adv_order`, `v_mom_adv_order`, `h_sca_adv_order` and `v_sca_adv_order` at 5; [dynamics-options.md](../dynamics-options.md) has the lines for Python, TOML and a WRF namelist. Per domain |
| `tke_adv_opt` | `tke_adv_opt` | 1 | 1, 3, 4 | transport of the prognostic subgrid TKE, read with `km_opt` 2 and 5: 1 positive definite, 3 and 4 (experimental) as for `moist_adv_opt`. WRF's 0 and 2 are refused by name. Per domain |
| `tracer_adv_opt` | `tracer_adv_opt` | 1 | 0, 1, 3, 4 | transport of the passive tracers of `tracer_opt = 2`; 3 and 4 experimental, WRF's 2 refused by name. Per domain |
| `chem_adv_opt` | `chem_adv_opt` | 1 | 1, 2, 3, 4 | transport of the chemistry and smoke fields of `chem_sets`; 3 and 4 experimental, WRF's 0 refused by name |
| `rk_ord` | `rk_ord` | 3 | 2, 3 | Runge-Kutta stages of the large step: 2 is WRF's midpoint form. Per domain |
| `top_lid` | `top_lid` | false | bool | false is WRF's open top, the default of a TOML file, of every named suite and of an imported WRF namelist since 3.1. true seals the model top (no vertical motion through it), which turns waves back into the forecast: on NCAR's CONUS 12 km restart hour the lid put PH RMS at 28.2 m2/s2 against 2.55 with the open top. A file that states `top_lid = true`, as files written before 3.1 do, keeps its lid; delete the line to open the top |
| `moist_cq` | -- (WRF derives cq from its moist state) | **true** | bool | applies whenever water vapor exists, including passive vapor with microphysics off; dry states bypass it. Explicit `false` is a verification counterfactual |
| `spec_zone`, `relax_zone`, `spec_exp` | `&bdy_control` | 1, `spec_bdy_width - spec_zone`, 0.0 | | An unstated `relax_zone` is the rest of the boundary zone (4 at the default width of 5). An imported namelist runs `spec_zone = 1` and `relax_zone = spec_bdy_width - 1` whatever it says, as `wrf.exe` does. `spec_exp` acts on the root (specified) branch only, exactly as in WRF's `lbc_fcx_gcx`; nonzero on a nested child is refused. `woof downscale --point` sets `relax_zone` to two parent cells and `spec_exp` to 0 |
| `relax_timescale_s` | -- (WOOF-ArWen) | 0.0 | >= 0 | Davies relaxation time scale in seconds on the first relaxed row: `fcx = ramp / relax_timescale_s`, `gcx = ramp / (5 relax_timescale_s)`. 0 is WRF's recipe (`0.1/dt`, `1/(50 dt)`, a time scale of 10 of the domain's own steps). A nest reads it in WRF's nested operation order. `woof downscale --point` sets it to the time a 20 m/s flow takes to cross one child cell, never shorter than 10 child steps |
| `relax_w` | -- (WOOF-ArWen) | false | bool | a specified domain relaxes `w` toward its boundary table and takes the table's `w` on the specified rows, as a WRF nest does. False is WRF's root rule: `w` is not relaxed and the specified rows copy the first interior row. Needs a `w` table (an offline child's parent history carries `W`); without one the run stops at its first step saying so. `woof downscale --point` sets it |
| `lbc_hydrometeor_envelope_km` | -- (WOOF-ArWen; WRF has no such key) | 25.0 | >= 0 | the stretch of edge, in km, whose median caps a lateral-boundary hydrometeor mass (cloud, rain, ice, snow, graupel, with its paired number) on the root's specified ring: each of the two forcing frames bracketing an interval is served at the smaller of its own value and the median, over half this stretch either way along the edge, of the two frames' mean; the ring is linear in time between them. 25 km is a deep convective cell: a cloud deck or snow band that covers most of it comes in as the source has it, and a cell that covers less than half of it is not poured in from a fixed point for the whole interval. 0 feeds the prepared linear table as it is. Through 3.0.15 the ring served the smaller frame's minimum over the stretch, which emptied broken cloud: a 3 km winter domain was fed 10% of its source's cloud water. The run record (`lateral_boundary_hydrometeors`) states the envelope and the fraction of the source's condensate the ring served, the dry run and the run-plan estimate state the envelope, and the stock-WRF export writes into `wrfbdy_d01` the tables served at the value the cache was prepared with (read by WRF only under `have_bcs_moist = .true.`; the key does not bind the cache, so a forecast at another value against the same cache is fed differently, and its own run record says so). Read only by a specified root whose source publishes hydrometeors |
| `lbc_outflow` | -- (WOOF-ArWen; WRF has no such key) | `"model"` | `"model"`, `"forcing"` | what the forced rows of a specified root hold. `"model"`: the forcing where the wind enters, the model's own air on its way out where it leaves. Below about 4 km a row's temperature and vapour are the frame's plus the departure of the first free row from the frame, all of it where the wind leaves or stands still (the frame's and the model's both), none where either enters at 3 m/s or more, and less where the ground steps between the two rows (none from about 350 m), and the result stays within 1 K and 1.5 g/kg of the frame there and the model on that row; cloud and rain pass out as the model has them; column mass and geopotential are the frame's, moved to what stands hydrostatically under the frame's geopotential at the model lid, so the frames still set the domain's mass; and on every side the frame's wind in the lowest 1.5 km or so is spread over that layer as the model spreads its own on the first free row, within a factor of two of the frame's. `"forcing"`: the frames whichever way the wind blows, WRF's zone; where they have drifted from the model they then hold a strip of other air that sinks, spreads and lifts the outgoing flow on the first free row into a line of storms, and frames from a source on pressure levels leave a calm border with a faster stripe inside it on the 10 m wind map. Strict numerics and a strict WRF process run `"forcing"` whatever the key says, and so do a nest, a digital-filter pass, an attached adjoint tape and a `relax_timescale_s` zone (`woof downscale --point`) |
| `relax_theta_inflow_only` | -- (WOOF-ArWen; WRF has no such key) | false | bool | read with `lbc_outflow = "forcing"` only, whose default replaces it; experimental, opt-in: a specified root relaxes theta on its relaxed rows (spec_zone to relax_zone - 1) only where the wind at that level enters the domain through the owning side; where it leaves, the model's own air is not pulled toward the forcing frames. WRF relaxes every relaxed cell, and frames that drift from the model then hold a strip along an outflow edge that sinks, spreads and lifts the outgoing flow on the first free row (an HRRR-forced 3 km run: a convection line along an outflow edge). The specified row, u, v, phi, mu, w and the moist fields keep WRF's treatment; a nest is untouched. Fast numerics only (refused under strict numerics and in a strict WRF process); a run on the held two-call relaxation (an attached tape) stops saying so, and batched ensemble members, tiled runs and the RK3 CUDA graph refuse it. It is array work after the ordinary relaxation kernel: no kernel text moves. No comparison against observations yet |

### Physics cadences and scheme knobs

| TOML key | WRF equivalent | default | allowed | note |
|---|---|---|---|---|
| `ra_lw_physics` | `ra_lw_physics` | -1 | 0 (off), 1 (WRF RRTM), 4 (RTE+RRTMGP), 90 (analytic proxy) | per-domain. The split spelling of the radiation selection, and the only spelling that can ask for a MIXED pair: `ra_physics = N` means N on both streams, so longwave off under Dudhia shortwave (0/1) and WRF RRTM under Dudhia (1/1) can be written no other way. `-1` means this table does not state it, and the stream takes `ra_physics` instead. Stating one half and leaving the other at `-1` is refused -- `ra_lw_physics and ra_sw_physics must both be explicit or both be -1` -- because a half-stated pair reads as a selection and resolves as the aggregate |
| `ra_sw_physics` | `ra_sw_physics` | -1 | 0 (off), 1 (WRF Dudhia), 4 (RTE+RRTMGP), 90 (analytic proxy) | per-domain, resolved by the same rule. Restating one engine on all three keys (`ra_physics = 4` beside `4`/`4`) is one selection written twice and resolves to that pair. A nonzero `ra_physics` beside a split pair naming a DIFFERENT engine is refused as a contradiction rather than resolved: the run and its receipts would name different radiation and nothing in the configuration says which was meant. Keep the pair and set `ra_physics = 0`, or drop both to `-1` and keep `ra_physics` |
| `radt` / `radt_minutes` | `radt` | 12.0 | minutes; 0 = every step | two names for one setting, per-domain; a `[[domain]]` that writes either overrides `[shared]` under both names. In a table that writes both, a positive `radt` wins and `radt = 0` leaves it to `radt_minutes` |
| `ra_call_offset` | `ra_call_offset` | -1; 0 in an exact run | -1, 0 | per-domain. Which step of each radiation interval computes radiation. -1 is the step that ends the interval, so the cloud and outgoing-longwave maps of a frame on that interval are one model step old; it holds for fixed and adaptive time steps. 0 is WRF's default, the step that begins the interval (steps 1, 1+interval, ...): those maps are then a whole interval, usually 15 minutes, older than the time printed on them. An exact run with an adaptive clock ignores the setting, as WRF does. The scheduler measured 956.5 ns versus 941 ns per decision, 15.5 ns extra within timer noise; it adds no GPU work outside the existing radiation calls. |
| `madwrf_opt` | `madwrf_opt` | 0 | 0, 1, 2 | per-domain. 1 requires `mp_physics=96`, `use_mp_re=0`; 2 transports three cloud tracers and nudges qc/qi/qs. Explicit options, default off. See [MAD-WRF evidence and measured cost](wrf-comparison/madwrf-port.md). |
| `madwrf_cldinit` | `madwrf_cldinit` | 0 | 0, 1 | per-domain satellite cloud initialization; needs an active qc/qi/qs package. Native initialized wrfinput clouds are restored once. |
| `madwrf_dt_relax` | `madwrf_dt_relax` | 60.0 | positive finite seconds | per-domain relaxation time for mode 2. |
| `madwrf_dt_nudge` | `madwrf_dt_nudge` | 60.0 | finite minutes >= 0 | per-domain duration of mode 2 nudging from the simulation start. |
| `bldt` | `bldt` | 0.0 | minutes; 0 = every step | surface layer + LSM + PBL interval |
| `cudt_minutes` | `cudt` | 5.0 with Kain-Fritsch, 0 (every step) with `cu_physics` 3, 5, 6 or 16 | minutes | those four run on the model step, so a written value above 0 is refused with them |
| `icloud` | `icloud` | 1 | 0, 1 (Dudhia); fixed 1 with any RRTMG spectrum | |
| `swrad_scat` | `swrad_scat` | 1.0 | >= 0 | Dudhia scattering |
| `no_mp_heating` | `no_mp_heating` | 0 | 0, 1 | disables microphysics latent heating |
| `mp_tend_lim` | `mp_tend_lim` | 10.0 | > 0, K/s | microphysics theta-tendency clamp |
| `morr_rimed_ice` | `morr_rimed_ice` | 1 (hail) | 0, 1 | Morrison dense ice identity |
| `wsm6_hail_opt` | `hail_opt` | 0 (graupel) | 0, 1 | WSM6 rimed-ice identity |
| `ntu_version` | no stock namelist spelling | `"wrf_481"` | `"wrf_481"`, `"wrf_480"`, `"wrf_471"` | NTU (`mp_physics = 56`) source generation. `wrf_481` is WRF 4.8.1: the scheme's own log-gamma (GAMLN) is replaced by the Fortran `LOG_GAMMA` intrinsic, computed as the correctly rounded `lgammaf` that gfortran calls on glibc 2.43 and later, and on history steps `refl_10cm` is the scheme's own DBZM. The new effective-radius outputs stay unwritten, as in WRF, which never sets `has_reqc` for NTU. `wrf_480` is WRF 4.8.0: the rain-graupel collection ratio is taken after its riming density is set. `wrf_471` reproduces the WRF 4.7.1 transcription, which reads that density before setting it. A WRF 4.8.0 namelist imports `wrf_480`; WRF 4.7 or older imports `wrf_471`. A generation change is refused on restart; an older header without the key means `wrf_471`. |
| `udm_version` | no stock namelist spelling | `"wrf_481"` | `"wrf_481"`, `"wrf_480"`, `"wrf_471"` | UDM (`mp_physics = 27`) source generation. `wrf_481` is WRF 4.8.1: `wrf_480` plus the 4.8.1 rain fall, which loads every level with positive rain and writes every level back after the semi-Lagrangian step (no `qrmin` zeroing). `wrf_480` is WRF 4.8.0: hail deposition joins the ice-nucleation supersaturation budget, and the graupel and hail fall densities are zeroed each substep. `wrf_471` reproduces WRF 4.7.1. A WRF 4.8.0 namelist imports `wrf_480`, older ones `wrf_471`. Import, restart and old-header rules as `ntu_version`. |
| `wdm7_version` | no stock namelist spelling | `"wrf_481"` | `"wrf_481"`, `"wrf_461"` | WDM7 (`mp_physics = 26`) source generation. `wrf_481` is WRF 4.8.1: the rain fall limits each level's outflow and inflow to the mass and number present, graupel and hail wet growth switch off their ice and snow collection, and the wet-growth constants are 4.8.1's. Each point evaluates its own wet-growth terms, where WRF 4.8.1 reads another point's (finding FQ15). `wrf_461` is the module WRF 4.6.1 through 4.8.0 ship; a namelist from those releases imports it. Absent from a restart header, it reads `wrf_461`. |
| `ysu_topdown_pblmix` | `ysu_topdown_pblmix` | 1 | 0, 1 | YSU top-down radiation-driven mixing |
| `ysu_version` | no stock namelist spelling | `"wrf_480"` | `"wrf_480"`, `"wrf_461"` | Corrected YSU default. WRF 4.8 MMM `550b5b4` removes the old efficiency offset and caps `0.2*8*tmp1` at 0.4. `[shared]` selects the generation; namelist import uses the corrected default and preserves an explicit physics-selector comment (`! gpuwm-physics-selectors-v1: {...}`). `wrf_461` under default arithmetic reproduces 2.8.9's YSU kernel, under its restart identity. Under `GPUWM_WRF_EXACT=1` it matches WRF 4.6.1 `bl_ysu_run` word for word on the 1,188-column test set, with the same declared exceptions as `wrf_480` (YSU surface drag removed on mixed BEP urban columns; the bounded PBL-height search on four-level columns), under its own restart identity, so a strict-mode `wrf_461` checkpoint from 2.9.0 or earlier is refused rather than continued with different arithmetic. Four-level shallow columns use the declared bounded PBL-height search and zero final TKE word. A generation change is refused on restart; old headers without a selector mean `wrf_461`. The corrected path uses the shared no-FTZ loader and WOOF's own math routines |
| `do_avgflx_em` | `do_avgflx_em` (&dynamics) | 0 | 0, 1 | Experimental, opt-in. Per-domain history-window means of mass-coupled wind fluxes, on the GPU. Writes `AVGFLX_RUM`, `AVGFLX_RVM`, `AVGFLX_WWM`; see [averaged fluxes](../averaged-fluxes.md) for intervals, checkpoints and output coverage. |
| `do_avgflx_cugd` | `do_avgflx_cugd` (&dynamics) | 0 | 0 | 1 is refused: the six convective fluxes WRF 4.6.1 averages come from Grell-Devenyi (`cu_physics=93`), and WOOF-ArWen's port of that scheme does not produce them. |
| `nwp_diagnostics` | `nwp_diagnostics` (&time_control) | 0 | 0, 1 | per-step UP_HELI_MAX running max (2-5 km updraft helicity, WRF cal_helicity), reset each history frame, restart-carried, trajectory-inert; the other WRF nwp_output maxima are not carried; wizard configs set 1 |
| `isftcflx` | `isftcflx` | 0 | 0, 1, 2, 3 | drag and roughness over water: 1 and 2 are the tropical cyclone drag, which levels off in strong wind; MM5 surface layers (1, 91) read 0-2, MYNN (5) 0-3. `woof cyclone-setup` writes 1 |
| `iz0tlnd` | `iz0tlnd` | 0 | 0, 1, 2 | MM5 sfclay land thermal roughness |
| `usemonalb` | `usemonalb` | false | bool | Monthly background albedo for Noah and RUC; the HRRR configuration recipe selects true; so does the HRRR suite (`thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1`) written by `woof domain` from any source |
| `rdlai2d` | `rdlai2d` | false | bool | Prescribed LAI for Noah and RUC; the HRRR configuration recipe selects true; so does the HRRR suite (`thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1`) written by `woof domain` from any source |
| `opt_thcnd` | `opt_thcnd` | 1 | 1, 2 | Noah soil thermal conductivity (Johansen/McCumber-Pielke) |
| `slope_rad` | `slope_rad` | 0 | 0, 1 | per-domain. WRF v4.7.1's slope-dependent surface shortwave: the land surface receives the flux on the local slope (direct beam by slope and aspect, diffuse part unchanged), and SWNORM is written. Needs a longwave, a shortwave and a land-surface scheme, as in WRF. Runs on moving nests, split across cards and streamed in tiles (each slab or tile then carries a halo as wide as the shadow search reaches, 30 columns at 1 km with `topo_shading = 1`) |
| `topo_shading` | `topo_shading` | 0 | 0, 1 | per-domain, with `slope_rad = 1`. WRF's terrain shadowing: a column in a neighbour's shadow gets the diffuse part only. On a hex mesh (WOOF column route, spherical meshes) the search steps along the sun azimuth at the cell's mean neighbour spacing and interpolates the terrain on the mesh's triangles (`woof/hex/topo_shading.py`) |
| `pbl3d_opt` | -- | 0 | 0, 1 | experimental, per-domain. 1 adds the horizontal terms of MYNN's turbulence budget (production by horizontal shear, transport, stable damping) and, over stable land, stability functions that follow the turbulence's anisotropy. Needs `bl_pbl_physics = 5`, `sf_sfclay_physics = 5` and `km_opt = 4`; refused streamed in tiles, runs split across cards. [Physics options](../physics-options.md) |
| `cloud_shadow_3d` | -- | 0 | 0, 1 | experimental, per-domain. 1 moves the surface direct beam onto the slanted path to the sun after each radiation call, so a cloud's shadow falls beside it, and spreads the cloud-scattered diffuse light over the ground it reaches. Needs `ra_sw_physics = 4`; refused with `swint_opt = 2`, streamed or split across cards. [Physics options](../physics-options.md) |
| `p3_wet_ice_refl` | -- | 0 | 0, 1 | experimental, `[shared]` only, output only. 1 counts the liquid on melting and wet-growing ice in P3's REFL_10CM. Needs `mp_physics` 50, 51 or 53. [Physics options](../physics-options.md) |
| `shadlen` | `shadlen` | 25000.0 | > 0, metres | how far the shadow search looks (`[shared]` only) |
| `swint_opt` | `swint_opt` | 0; 1 in files written for the HRRR suite | 0, 1 | `[shared]` only (one value for the run, as in WRF). 1 is WRF's shortwave interpolation between radiation calls, as operational HRRR runs it: each radiation call fits the column's surface direct and global shortwave as a power of the solar zenith cosine, and every step rewrites SWDOWN, SWDDIR, SWDDIF, SWDDNI and GSW at the current sun, night columns zero. Needs the RRTMG shortwave (`ra_sw_physics = 4`). 0 holds the radiation call's fluxes for the whole interval. Checkpoints bind it; prepared bundles do not |
| `aer_opt` | `aer_opt` | 0; 3 in files written for the HRRR suite | 0, 1, 2, 3 | `[shared]` only. Active values require legacy RRTMG shortwave (`ra_sw_physics = 4`, `ra_rrtmg_variant = "rrtmg_legacy"`). 1 uses the six-type Tegen aerosol climatology; in fast numerics each nest evaluates it on its own columns and pressure, where WRF forces domain 1's `aerod` into the nest, and strict numerics refuses a nest. 2 uses prescribed aerosol optical properties; gridded options require auxiliary input 15. 3 uses Thompson water- and ice-friendly aerosol numbers and requires `mp_physics = 28`. Checkpoints bind it; prepared bundles do not |
| `alb_sol` | `alb_sol` | 0; 1 in files written for the HRRR suite | 0, 1 | `[shared]` only. 1 updates sun-angle-dependent land albedo `ALBSOL` and background albedo `ALBBCKSOL` on radiation steps. Shortwave uses `ALBSOL`; RUC uses both fields and retains the fractional sea-ice blend. In such a run `ALBSOL` is the albedo of the ground, with the snow that falls or melts; the written `ALBEDO` keeps the start's value, as in HRRR's code. To map it: `woof render ... --products var:wrf_albsol`. Needs active shortwave and the MODIS21 land-use categories. HRRR namelist imports honor the supplied value; the HRRR suite runs 1 from every start, as hrrr_wrf.nl does, and so do the shipped HRRR demos and the solar-albedo monthly RUC legacy-RRTMG template. Other configurations remain at 0. With USGS land classes write 0. Checkpoints bind it when enabled; prepared bundles do not. Stock WRF 4.6.1 export omits this fork-only key, and its comparison receipt records that the stock arm does not apply the correction |
| `num_soil_layers` | `num_soil_layers` | 4 | scheme-defined | WOOF-ArWen *refuses* a count the scheme does not define where WRF silently overwrites it |
| `nest_microphysics_transition` | -- | `same-scheme-only` | + `mp8-to-mp18-mass-diagnosed-v1`, `mp-edge-mass-diagnosed-v1` | WOOF-only, one-way nest MP edges. Left at the default, a mixed edge between two ported schemes resolves to the closure that pair takes (`mp8-to-mp18-mass-diagnosed-v1` for Thompson over NSSL-2, the matrix id for every other pair) and the coupler receipt records the requested and the effective policy; naming the pair's own id pins it, and naming the other mixed id is refused. An `mp_physics = 28` child entering from another scheme is seeded with WRF's own non-aerosol-aware droplet number and aerosol floors, named in the receipt |

The spelling is not part of the selection anywhere, including where a
configuration is checked against a named physics profile. A profile
pins the split pair; a configuration that reached the same two engines
through `ra_physics` matches it, which is what makes `woof
import-namelist` output runnable under the profile its namelist named
(the importer emits the aggregate for a coupled pair, and for radiation
off).

Both radiation selectors are per domain, and so are the six keys that
travel with them (`ra_physics`, `ra_rrtmg_variant`,
`wrf_rrtmg_compatibility`, `o3input`, `use_mp_re`, `swrad_scat`). Every
domain builds its own radiation driver, and spectrum composition, CAM
ozone parent transport and shared workspace sizing all resolve per
domain, so a parent running RTE+RRTMGP on both streams can carry a child
running the legacy RRTMG longwave against Dudhia shortwave -- that exact
tree is loaded, resolved and round-tripped through the rendered
experiment document in `tests/test_cam_ozone.py`. Requiring the streams
to match tree-wide would refuse a configuration the engine runs. A
domain that states neither key still takes the `[shared]` value, so no
experiment written before the split moves. Which VALUES each stream
implements, and how far each is verified, is the radiation section of
[PHYSICS.md](PHYSICS.md).

Scheme selectors (`mp_physics`, `bl_pbl_physics`, `ra_lw_physics`,
`ra_sw_physics`, `sf_sfclay_physics`, `sf_surface_physics`,
`cu_physics`) and their
allowed values are the subject of [PHYSICS.md](PHYSICS.md). Selectable
in the TOML schema is deliberately wider than runnable: readiness is
owned by `woof/physics_compat.py`, which fails closed with a complete
port receipt, and the importer's runnable sets are narrower still.

GBM uses `bl_pbl_physics = 12` with `sf_sfclay_physics = 1` or `91`,
matching WRF's MM5 surface-layer requirement. It also requires moist
microphysics carrying both cloud water and cloud ice. Its TKE and mixing
length stay local to each domain and ensemble member and are carried by
checkpoints. History includes `TKE_PBL`, `EL_PBL`, `EXCH_TKE`, `EXCH_H`,
`EXCH_M`, `PBLH`, `KPBL` and `UST`. With this scheme, `scalar_pblmix = 1`
uses its heat exchange coefficient through the shared CUDA diffusion
path for the selected microphysics' extra scalars. A stock WRF directory
runs through `woof go --wrfinput CASE --outdir OUTPUT`; see the
[GBM oracle and replay guide](../../tools/gbmpbl_wrf461_oracle/README.md)
for the retained proof and the limits of the forecast evidence.

#### Solar sites on hex

On hex, `swint_opt` is a `--physics` key of WOOF's physics (`woof hex
forecast --physics swint_opt=1`). It is an engine setting, so it moves the
selection onto the engine's generic column seam, whose `PhysicsDriver`
builds the same swint carrier the WRF-like core does on the mesh's
columns. The seam's per-step SWDOWN, SWDDIR, SWDDNI, SWDDIF and GSW are
bitwise the WRF route's on the same inputs
(`tests/test_hex_solar_gpu.py`). Two more `--physics` keys belong to hex
and are never handed to the engine:

| key | default | values | meaning |
|---|---|---|---|
| `solar_sites` | off | a PV-system CSV path | the `[output] solar_sites` window and its `solar_d01_<time>.nc` sidecar on the mesh's cells (see [OUTPUT-VARIABLES.md](OUTPUT-VARIABLES.md#solar-site-pv-power-non-wrf)) |
| `solar_history` | 0 | 0, 1 | 1 adds `swddir`, `coszr` and `swdownc` to every history frame |

On WOOF's physics both need the generic seam. With no engine setting in
the selection they are refused by name, and the refusal names `swint_opt`
as the remedy. Same-host multi-card runs and local time stepping refuse
them too.

An MPAS v8.4.2 suite (`--physics-suite convection_permitting`) takes the
same two keys with the RRTMG shortwave. The window samples `swdnb`,
`swddni`, `swddif`, `t2m`, `u10`, `v10`, `sfc_albedo`, `snownc` and
`swdnbc` after every step; the irradiance is the last radiation call's.
`solar_history = 1` adds `swdnb`, `swddir`, `swddni`, `swddif`, `coszr`
and `swdnbc` to the default `output` stream; a streams file of your own
names them itself. `solar_sites` is refused by name with same-host cards, local time stepping and a moving region.

The suite also takes `swint_opt` and `couple_farms` with the RRTMG
shortwave, off by default. `swint_opt = 1` moves the surface shortwave
with the sun on every step, Noah's `gsw` included. `swint_opt = 2` is
FARMS, which only writes `swdnb`, `swddir`, `swddni` and `swddif` unless
`couple_farms = .true.` hands its shortwave to the land surface and sea
ice too. `solar_tsi_opt = 1` (with `solar_tsi_source` and
`solar_tsi_mode`) scales the shortwave by the measured solar irradiance,
and `alb_sol = 1` gives snow-free land HRRR's sun-angle albedo.
`aer_opt = 1` and `2`, with the `aer_*` keys, add WRF's shortwave aerosol;
gridded fields need a positive `aer_auxinput15_interval`. The `woof hex regional` rows
`solarfarm-1km` and `solarfarm-3km` carry WRF-Solar's physics on a
variable-resolution cut centred on the point:
- Thompson microphysics;
- MYNN-EDMF with its subgrid clouds handed to radiation;
- Noah-MP;
- RTE+RRTMGP every 300 s on the 1 km row and every 540 s on the 3 km row;
- `swint_opt = 1`, `solar_history = 1` and no cumulus.

Each row needs `--forecast-arg=--physics=solar_sites=/abs/sites.csv`:

```
woof hex regional --row solarfarm-3km --point 35.00,-106.00 --cycle 2026-06-21T00 \
    --forecast-arg=--physics=solar_sites=/abs/sites.csv
```

### Correct mode (`[shared]`)

Correct mode is the default. It fixes defects that WRF itself carries
(water budgets, and the fork's quirk ledger FQ1-FQ13, see
`woof_quirk_corrections`), one key per scheme, each `true` by default and read only by the
schemes named in its row. Setting a key to `false` in `[shared]` runs that
scheme's WRF-matched arithmetic, on every route. The HRRR route takes every
key but `hydrometeor_handover_numbers` from the TOML it is bound to; that one
its preparation reads, and the WRF namelists it prepares from have no key for
it, so `false` there is refused by name. Strict WRF mode (`GPUWM_WRF_EXACT=1`)
forces the WRF-matched arithmetic for every scheme. The run receipt's `correct_mode` block lists the
findings each domain's schemes carry: `applied_findings` (corrected in this
run) and `uncorrected` (carried with no correction). An engine
configuration has no `[physics]` table; `physics.mode` is not an engine key.

| key | schemes | finding | what `true` changes |
|---|---|---|---|
| `wsm6_conservative_surface` | WSM6 (`mp_physics = 6`) | WB5 | the below-ground part of the lowest falling cell is booked as surface rain with the remap's sloped profile, not the flat cell mean, so column water plus surface precipitation closes |
| `wdm6_conservative_surface` | WDM6 (16) | WB5 | the same, in WDM6 |
| `wsm3_conservative_surface` | WSM3 (3) | WB5 | the same, in WSM3 |
| `wsm5_conservative_surface` | WSM5 (4) | WB5 | the same, in WSM5 |
| `wsm7_conservative_surface` | WSM7 (24) | WB5 | the same, in WSM7 |
| `ntiedtke_dry_mass_coupling` | New Tiedtke (`cu_physics = 16`) | WB4 | moist-mass tendencies are scaled onto dry-mass mixing ratios |
| `cumulus_dry_mass_coupling` | Kain-Fritsch (`cu_physics = 1`), KF-CuP (10), multi-scale Kain-Fritsch (11), Grell-Freitas (3), Grell 3D (5), Grell-Devenyi (93), Betts-Miller-Janjic (2), CAM's Zhang-McFarlane (7), the original Tiedtke (6) and the Arakawa-Schubert schemes (14, 94, 95, 96) | WB4 | the water the scheme takes from the column is the water it rains; without it they differ by the layer's vapour, 1 to 2 % of the convective rain in warm air. Since 3.1 the ice that the original Tiedtke, Zhang-McFarlane and New Tiedtke (16, by `ntiedtke_dry_mass_coupling`) leave in the anvil becomes cloud of a microphysics without ice (Kessler, WSM3, Eta-Ferrier); WRF drops it |
| `cumulus_rain_ends_with_hold` | the Kain-Fritsch schemes (1, 10, 11, 99) | WB4 | an event's rain stops when the drying that pays for it stops, not at the scheme's next call |
| `tiedtke_closed_budget` | the original Tiedtke (6) | TK1 | the scheme rains no more than it takes from the column (WRF's makes 3 to 4 % of its rain from nothing, in few deep clouds), and cloud water that freezes on its way up warms the air instead of cooling it |
| `kf_closed_heat` | the Kain-Fritsch schemes (1, 10, 11, 99) | KF2 | the scheme's column keeps its heat; WRF's loses 5 W/m2 on average where it rains and 29 W/m2 or more in one raining column of twenty, all in the cold air its downdrafts leave near the ground |
| `sas_closed_budget` | the Arakawa-Schubert schemes: KIAPS (14), GFS 2015 (94), old GFS (95), YSU's New SAS (96) | SA1 | the column loses the water it rains and the ice the clouds leave comes with its heat; WRF's take 3 to 6 % more water than they rain (the old GFS scheme's water closes) |
| `nscv_closed_budget` | NCEP shallow convection (`shcu_physics = 4`) | SA1 | the same; WRF's takes 10 % more water than it rains |
| `shallow_dry_mass_coupling` | UW (`shcu_physics = 2`), GRIMS (3) and NCEP (4) shallow convection | WB4 | the vapour, cloud water and ice a scheme moves are counted on the model's own air; without it the column gains or loses up to 1.6 % of the moisture moved |
| `uwshcu_surface_rain` | UW shallow convection (2) | UW1 | all of the scheme's rain reaches the ground; WRF divides it by the time step in seconds |
| `thompson_cloud_surface_booking` | Thompson (`mp_physics = 8`) and aerosol-aware Thompson (28) | WB1 | cloud water that settles out of the lowest level is kept in `CLOUDNC` (mm, `CLOUDNCV` per call) instead of being lost; no other output changes |
| `gf_deep_rain_evaporation_booking` | Grell-Freitas (`cu_physics = 3`) | FQ1 | deep surface rain no longer also counts the downdraft evaporation the tendencies return to vapour |
| `ysu_surface_heat_exner` | YSU (`bl_pbl_physics = 1`), not with BEP/BEM | FQ2 | the surface heat flux enters the column as `HFX`, not `HFX*pi` |
| `mynn_sfclay_psih_zolzt` | MYNN surface layer (`sf_sfclay_physics = 5`, `mynn_sfclay_variant = "wrf_461"`) | FQ3 | the 2 m / 10 m heat profile is integrated from `zt/L`, as its log term is |
| `noah_smc_floor_booking` | Noah (`sf_surface_physics = 2`), not with WRF-Hydro | FQ4 | the water Noah adds at its 0.02 soil-moisture floor comes from the layer below or the drainage |
| `thompson_rain_snow_closure` | Thompson (`mp_physics = 8, 28, 38`) | FQ5 | below 0 C the rain-snow collection's graupel gain equals what rain and snow lose after their limiters |
| `rrtmg_lw_model_top` | legacy RRTMG longwave (`ra_lw_physics = 4`, `ra_rrtmg_variant = "rrtmg_legacy"`) | FQ6 | the model-top interface and top layer temperatures are kept, and the standard profile above them is anchored at the model-top interface |
| `thompson_lamc_updated_rc` | aerosol-aware Thompson (`mp_physics = 28, 38`) | FQ7 | the cloud-water balance forms the cloud slope from the updated cloud mass, not the entry mass |
| `noah_land_ice_rain_runoff` | Noah (`sf_surface_physics = 2`), land-ice points | FQ8 | liquid rain that falls on land ice is booked as surface runoff, where WRF drops it |
| `noah_snow_series_conductivity` | Noah (`sf_surface_physics = 2`), snow-covered land points | FQ9 | the soil heat flux under snow blends the series (harmonic) snow-soil conductivity WRF computes and never reads, not the arithmetic mean |
| `mynn_sfclay_q2_land_cap` | MYNN surface layer (`sf_sfclay_physics = 5`, `mynn_sfclay_variant = "wrf_461"`) | FQ10 | the 1.05 times lowest-level cap on the 2 m mixing ratio runs over land only, as the surface driver's does, not over water |
| `kf_capped_downdraft_rain_floor` | Kain-Fritsch eta, KF-CuP and MSKF (`cu_physics = 1, 10, 11`) | FQ11 | the capped downdraft's rain flux `TRPPT - TDER` is floored at zero, so `RAINCV` is never negative |
| `diff_metrics_seam_slope` | WRF's mixing package on a periodic axis | FQ12 | the top w level's coordinate slope at a periodic seam is filled like every other column's, not left at zero |
| `pd_adv_west_courant` | positive-definite transport (`moist_adv_opt = 1`) on a specified or nested domain | FQ13 | the second-order west face forms its Courant number as `ru*dt/dx/mu`, as every other face does, not `(ru/mu)*dt/dx` |
| `eps_deng_w_factor` | WRF-Solar EPS `pert_deng` with Deng's shallow cumulus (`shcu_physics = 5`) | FQ16 | the Add scales the w Deng reads by `pert_deng_w`, the factor its Remove divides by, not `pert_deng_t` |
| `rhs_ph_specified_x_fourth` | `rhs_ph` sixth-order branch (`h_sca_adv_order = 5, 6`) on a specified or nested domain | FQ17 | x mass columns 2 and `nx-3` take the fourth-order geopotential advection y's rows 2 and `ny-3` take, where WRF gives them none |
| `afwa_ptype_cloud_top_intent` | AFWA precipitation type (`afwa_ptype_opt = 1`) | FQ18 | the cloud top is the first level from the top above 80% RH (re-taken only after a level at or below 70% ends the layer), not WRF's `.and./.eqv.` reading that re-takes it at every level that is not a saturated continuation |
| `rrtm_lw_cold_cloud_ice` | RRTM longwave (`ra_lw_physics = 1`) under WSM3 or Eta Ferrier | FQ19 | cloud below 273.15 K is radiated as ice, not dropped (WRF overwrites the re-phased ice with the zero dummy `QI3D`) |
| `wdm7_rain_fall_conserves_water` | WDM7 (`mp_physics = 26`, `wdm7_version = "wrf_481"`) | FQ21 | the rain fall hands each level the rain the level above gave up, where WRF 4.8.1 caps it by what that level still holds and loses the rest |
| `nest_keeps_parent_ice` | two-way Kessler nest (`mp_physics = 1`, `nested = true`) under Thompson (`mp_physics = 8`), or WSM5 nest (`mp_physics = 4`) under a parent with graupel or hail | FQ22 | the nest leaves the parent its ice, and the parent's microphysics is held on the columns the nest feeds back; off, the nest's zero ice is written over the parent's |
| `bioemi_ket_added_once` | WRF-Chem simple Guenther biogenics (`bio_emiss_opt = 1`, RADM2 and RADM2SORG) | FQ23 | the biogenic ket flux is added once, where WRF's `add_biogenics` adds it in its common block and again in its CRIMECH block |
| `kf_convective_snow_ratio` | Kain-Fritsch eta, KF-CuP and MSKF (`cu_physics = 1, 10, 11`) under Noah (`sf_surface_physics = 2`) | FQ27 | Noah's snow ratio is the frozen share of all of `RAINBL`: KF's own frozen share (0 where its downdraft melts it) weighted by its rain, where WRF types KF's precipitation with the microphysics' ratio; the `SR` history field is unchanged |
| `thompson_warm_rime_to_rain` | Thompson (`mp_physics = 8, 28, 38`), RCON (`29`) | FQ26 | cloud water snow and graupel collect at or above 0 C goes to rain (WRF's `dt > 120 s` branch at every `dt`), not to frozen mass that then melts with Lf cooling it never released; RCON keeps its own twin repair (that rime is charged its heat of fusion), which skipping FQ26 leaves out as exact mode does |
| `noahmp_dvic_defined_start` | Noah-MP dynamic VIC runoff (`sf_surface_physics = 4`, `opt_run = 8`) | FQ28 | the depth the first saturation-excess call reads starts at `MIN(I_MAX - I_0, DP)`, the sibling branch's value, where WRF reads an unassigned local (the port: a NaN, so always the third iteration) |
| `noahmp_dvic_capacity_base_floor` | Noah-MP dynamic VIC runoff (`sf_surface_physics = 4`, `opt_run = 8`) | FQ29 | the third iteration's infiltration-curve base is floored at 0, the routine's own other branch, where a negative base gives the column a NaN surface runoff |
| `noahmp_dvic_i0_moisture_floor` | Noah-MP dynamic VIC runoff (`sf_surface_physics = 4`, `opt_run = 8`) | FQ31 | the top-layer moisture the infiltration capacity `I_0` is computed from is floored at 0, the floor the routine sets after infiltrating, where a soil substep's negative moisture gives a negative base, a NaN `I_0` and a NaN runoff |
| `gf_thin_layer_downdraft` | Grell-Freitas (`cu_physics = 3`, `cu_gf_version = "gfl_873b414"`) | FQ33 | Grell-Freitas scales the downdraft's profile with a constant that does not overflow where WRF's gamma function does and returns NaN tendencies on thin layers |
| `temf_calm_exchange_floor` | TEMF surface layer (`sf_sfclay_physics = 10`) | FQ24 | the TEMF surface layer's exchange coefficients take the velocity scale with its 0.01 m/s floor, where WRF floors only the carried value and still air gives zero coefficients and NaN over land |
| `morrison_aero_vapour_limit` | aerosol-aware Morrison (`mp_physics = 40`) | FQ25 | aerosol-aware Morrison scales ice nucleation and deposition to the vapour a cell holds where they would take more, where WRF leaves vapour negative in very cold air |
| `eclipse_dims_every_shortwave` | CAM, Fu-Liou-Gu, RRTMG-K and GFDL Eta shortwave (`ra_sw_physics = 3, 7, 14, 99`) under an eclipse (`ra_sw_eclipse = 1`) | FQ32 | the shortwave is dimmed by `1 - obscur` after the call, as the schemes WRF hands the obscuration are, where WRF radiates the full sun under the shadow |
| `shinhong_bep_rural_drag` | Shin-Hong under BEP or BEP+BEM (`bl_pbl_physics = 11`, `sf_urban_physics = 2, 3`) | FQ44 | the scheme removes the whole of its own first-level drag, so the drag enters once, through the BEP couple's `a_u`/`a_v` that already hold the rural share, where WRF 4.8 removes only the urban share and applies the rural drag twice on every column that is not wholly urban |
| `diff_6th_rate_per_second` | sixth-order filter (`diff_6th_opt = 1, 2`) | FQ20 | the filter factor is the fraction removed per step at WRF's step guideline (6 s per km) and is composed over the run's `dt`, so the damping per second does not depend on `dt` (WRF's per-step fraction damps as `1/dt`) |

A checkpoint resumes only under the settings it was written with; a
mismatch is refused, and the refusal names the key to set. A checkpoint from
before `gf_thin_layer_downdraft`, `temf_calm_exchange_floor` or
`morrison_aero_vapour_limit` existed resumes
without that correction, with one line per domain saying so, also under
`woof_quirk_corrections = "all"`; a configuration that names the key and turns
it on is refused. The other
corrections go the same way when a one-domain checkpoint of an earlier release
is continued. A nested checkpoint resumes only on the build that wrote it.
On the hex column route an older checkpoint also
needs `--restart-other-build`, as any checkpoint of another build does.
Leave `--physics-correct-skip` as it was in the run that wrote it: the newer
correction stays off without it, and another skip list is refused.

Data assimilation (`woof var`, docs/var.md) takes its WRFDA quirks as
options, not `[shared]` keys. Hybrid 4D-Var (`--4dvar` with an ensemble,
WRFDA's `ensdim_alpha > 0`) has `--var4d-hybrid-increment`
(`Var4D.hybrid_increment`): `add` by default (corrected), the analysis
holds the static and ensemble increments the cost was minimised with;
`wrfda` (exact) writes WRFDA's analysis, which `da_solve.inc` 1030-1033
rebuilds without the ensemble increment. The parity gates run `wrfda`.
In `wrfda` mode the `&wrfvar1 write_increments` switch of `--namelist`
(default `.false.`) is honoured as WRFDA does: with `.true.` the next
outer loop's boundary values come from the static-only analysis while the
tendencies keep the hybrid increment (`da_transfer_xatoanalysis.inc`
24-27). The corrected default ignores it (values and tendencies agree).

### `[perturbation]` -- initial-state theta bubbles (WOOF-only)

Adjusted initial conditions for real-data experiments: one or more
warm bubbles added ONCE to the initial potential temperature after the
base real-data state is final, WRF's `em_quarter_ss` cosine-squared
shape evaluated in geographic coordinates. No WRF namelist can express
this block (stock WRF has warm bubbles only in its idealized
initializers), so `import-namelist` never emits it. Applied per domain
inside each domain's own `initialize_real` -- real-data nest init
re-ingests the source analysis per domain, so a bubble inside a nest's
footprint reaches the nest through the nest's own init, not through
the parent's state. Domains with a delayed start take no fresh bubble
(they initialize from the analysis at activation time). Absent block =
byte-identical prepared state and an unchanged experiment fingerprint.

```toml
[[perturbation.bubbles]]
center_lat = 38.5        # degrees
center_lon = -99.5
center_height_m = 1500.0 # bubble center, metres AGL
radius_km = 10.0         # horizontal radius
depth_m = 1500.0         # vertical HALF-depth
amplitude_k = 2.5        # peak theta perturbation, K (above 10 K warns)
rh_preserve = false      # optional: adjust qv so RH survives the theta change
```

The block is honored on two routes: `woof run` / `woof ingest`
(applied inside each domain's `initialize_real`, geopotential
rebalanced) and the prepared domain-tree forecast runner (`woof sim`
or `woof go` on a tree; applied to the restored sealed states, then
the geopotential is rebalanced at the held pressure as WRF's
`em_quarter_ss` does -- the preparation stays the pure analysis, so a
bubble-on arm and its control can share one preparation).
Preparing a domain tree takes the block on every source: GFS, the
mapped sources (HRRR pressure levels among them), ERA5 and native HRRR
all leave their arrays unperturbed and record the bubbles in the
preparation receipt (`proof.json`, or `receipt.json` for a native HRRR
tree) as an `initial_perturbation` entry with status
`DEFERRED_TO_FORECAST_INITIALIZATION`, the same document whichever
source wrote it. The companion stock-WRF file set cannot carry a
deferred bubble: a tree preparation that asks for it as optional (the
default) records that export as refused, and one that requires it is
refused before any source is decoded.
Refusals (never silent): unknown keys; nonpositive
`radius_km`/`depth_m`/`amplitude_k`; a center outside the
coarse domain; an enabled bubble that touches zero cells on a domain
that contains its center; a bubble that heats a layer above the top of
the radiation's temperature table (355 K under RTE+RRTMGP, which stops
the forecast at step 1 on such a layer); `rh_preserve` building more
than 0.09 kg/kg of water vapour (3 km forecasts that built 0.092 kg/kg
and more went non-finite within six minutes; 0.084 kg/kg ran). Routes
that do not thread the block refuse it by name rather than dropping
it: the single-domain prepared runner applies no bubble, so a
single-domain preparation on any source refuses the block before it
decodes a source file, as do `woof go`, `woof check` and `run-plan`
on a single-domain prepared configuration. An `amplitude_k` above
10 K runs with a warning that names it beside WRF's 3 K idealized
bubble, and the warning is recorded in the
receipt. What was actually written
-- per-domain cells touched, max theta delta, qv adjustment under
`rh_preserve` -- lands in `initial-perturbation.json` in the run
directory (the tree runner's `evidence/`), written before integration
starts.

### `[spectral_numerics]` -- Level-2 regional spectral operators (WOOF-only)

Optional, default off, and off is bitwise inert.  Scale-selective
spectral hyperdiffusion of chosen scalars and divergent-mode wind
damping, fired once per completed slow large step in `off` / `shadow`
(receipts only, state-bitwise inert) / `apply` (opt-in) modes, with
hash-bound step receipts feeding the run capsule.  Full schema, the
boundary and streamed-domain refusals, and the CLI evidence door
(`woof spectral-op`) are documented in
[LEVEL2_SPECTRAL_NUMERICS.md](LEVEL2_SPECTRAL_NUMERICS.md).  A present
table binds the restart identity; an absent table leaves every existing
fingerprint untouched.

### `[ingest]` -- ingest policy (WOOF-only)

Ingest policy every config can carry, with no `[case_data]` needed:
`soil_texture_downscale` (below); `lake_ice`, for the start of every source; the
GFS route's `gfs_lake_skin`; `gfs_snow_convention`, for every source whose snow water is
NCEP's global field, read or borrowed
([GFS humidity, snow and model-top preparation](#gfs-humidity-snow-and-model-top-preparation));
`snow_depth`; and `cloud_fields`.

`cloud_fields = "source"` (the default) starts a run with the cloud water, cloud
ice, rain, snow and graupel its source publishes, and passes them through the
edges at every forcing time. `cloud_fields = "wrf"` keeps to what the source's
WPS Vtable reads, so a run from GFS, GEFS, NARR, ERA5, ECMWF open data, ICON-EU,
ICON global or RAP at 32 km starts with a clear sky and its edges carry water
vapour only; a run from RRFS or `rap13` keeps its cloud at the start, and its
edges carry water vapour only. It is the default under strict numerics and under
`water_temperature_policy = "wrf_compat"`.
[SOURCES.md](SOURCES.md), "Cloud, rain and snow in the air at the start", lists
what each source gives.

`snow_depth = "source"` (the default) gives the snow of a start the depth or
density its source publishes. `snow_depth = "wrf"` lays the snow water of GFS,
of ERA5 and of a lending analysis at 200 kg/m3, as WPS and real.exe do, and is
the default under `water_temperature_policy = "wrf_compat"`. The sources are
listed one by one in [SOURCES.md](SOURCES.md), "Snow and sea ice at the start".

This switch disables a deliberate divergence from WRF that removes the
forcing grid's imprint from the initial soil state. Its measured scope is
soil-state structure, not an observation-based forecast-skill improvement.

```toml
[ingest]
soil_texture_downscale = false   # default: true
```

A forcing model delivers its soil state on its own mesh -- 0.25 degrees
for GFS and ERA5 -- and stock WRF uses the interpolated result as-is, so
`SMOIS` holds no information below the source spacing and retains that
imprint in the soil state. Boxes in analysis-time 2 m dewpoint instead come
from the interpolated near-surface fields, which this operation does not
touch. In the measured run, later dewpoint frames had no source-mesh
signature with or without the change, and the block-scale amplitude moved
by 0.9 percent ([soil-state measurements](../soil-texture-downscaling.md)).
WOOF-ArWen carries soil moisture across the resolution change as Noah's own
degree-of-saturation ratio and reconstitutes it against the target
grid's own 30 arc-second soil texture, and anchors the deep `TSLB`
layers on the sub-source-cell part of `TMN` with WRF's own
linear-in-depth weight. Both are ON by default and apply on every
route, nests included. ECMWF soil moisture is [put on that texture by the land-model conversion](../soil-texture-downscaling.md#soil-water-from-another-land-model).

`soil_texture_downscale = false` restores the previous WOOF-ArWen behaviour byte
for byte: the interpolated source soil state is used as-is, as stock WRF does,
without texture reconstitution. This is not byte identity with WPS/real.exe:
WOOF-ArWen's masked surface and soil interpolation differs from METGRID's
([WRF-INTEROP.md](WRF-INTEROP.md)). Every run records the soil-state source
resolution -- and whether the reconstitution ran -- under
`soil_texture_downscale` in `proof.json`, and preparation prints an
advisory when the model resolves more than five cells across one source
cell. Refusals (never silent): an unknown key in the table, or a
non-boolean value. Full rationale, the WRF references, and the
measurements in `docs/soil-texture-downscaling.md`.

### `[hydro]` -- the forecast's own hydrology request

Hydrology is off unless asked for. A forecast configuration asks for it with

```toml
[hydro]
enabled = true
```

which couples NextGen hydro exactly as `woof go --hydro on` does: the door
finds or builds the fabric that covers the domain, and a domain no fabric
covers is refused with each gap named. `woof go`, `woof check` and the
one-domain runner started without `go` all read it; `--hydro on|off` on the
command line overrides it. `enabled = false` keeps hydro off. The other keys
are the runtime settings of [HYDRO.md](HYDRO.md#settings-and-runtime-composition):
`realization`, `numerics` (`"fast"` or `"strict"`), `interval_seconds`,
`routing_interval_seconds`, `time_origin`, `driver_factory` and
`output_factory` (each `"woof.<module>:<callable>"`), `fabric_manifest`,
`[hydro.settings_bindings]`, `[hydro.reference_bindings]` and
`[[hydro.stages]]`, plus any key a shipped realization row sets by default.
Refusals (never silent): an unknown key, with the near spelling; a
non-boolean `enabled`; another numerics mode; a realization the table does
not hold or admit; a non-positive interval; a factory outside `woof`.

### `[radar_heating]` -- radar latent heating for the first part of a forecast (WOOF-only)

For the first `active_minutes` of a deterministic forecast, the model's
microphysics heating is replaced wherever a reflectivity window says what
is there, by NOAA's HRRR rule (`woof/da/radar_tten.py`). After that the
model runs free. Off when the table is absent.

```toml
[radar_heating]
windows = "windows/stormscope"   # required: <root>/<YYYYmmddTHHMMZ>/ref.f32 per window end
window_minutes = 10              # default 15; must divide active_minutes
active_minutes = 120             # default 60; forced period from the run start
latent_heat_period_min = 20      # NOAA dt_cond
strict_suppression = false       # observed clear means exactly zero heating
pbl_extension = false            # heat down to the PBL top where 200 hPa is observed
mp_tend_lim = 0.07               # HRRR's microphysics clamp, K/s, only while forced
anchor = "start"                 # or "restart": a resumed leg is its own forced period
```

| key | type | default | meaning |
|---|---|---|---|
| `windows` | path | none (table absent = off) | window root; a relative path is anchored at the config file |
| `window_minutes` | number | 15 | window length; must divide `active_minutes` |
| `active_minutes` | number | 60 | forced period from the run start, then pass-through |
| `latent_heat_period_min` | number | 20 | NOAA dt_cond |
| `strict_suppression` | bool | false | WOOF option, as in DA lane 6 |
| `pbl_extension` | bool | false | WOOF option, as in DA lane 6 |
| `mp_tend_lim` | number | 0.07 | HRRR's microphysics clamp, applied only while forced |
| `anchor` | string | `"start"` | `"restart"`: a leg resumed from a checkpoint is forced from the restart, its windows ending at restart + n × `window_minutes` (a cycle's legs) |

The forcing attaches at the run start and reads the window ending at start
plus n times `window_minutes`, for n = 1 to `active_minutes /
window_minutes`. There is no arrangement key: an observed pre-forecast hour
is "start an hour early with observed windows", a nowcast is "start at the
analysis with nowcast windows". Windows come from `tools/radar_tten_windows.py
--grid-prepared` (observed Level II) or `rw_nexrad grid-composite` (a 2D
nowcast or the MRMS composite, see `docs/nowcast-frames.md`).

The prepared door also takes the table on its command line
(`--radar-heating-table JSON`), so one preparation serves the unheated
control and every heated arm. A table inside the door's
`--experiment-config` works the same way: the door cuts it out and binds
the rest to the preparation, writing that copy beside the config as
`<name>.bound-<digest>.toml` so the config's relative paths still resolve.
When the preparation was made from the config with the table in it, the
door keeps the config whole instead. `woof go` on the HRRR route forwards
the table as the flag and prepares without it. `woof sim
--radar-heating-table` relays it to either prepared runner.

On a prepared tree the runner heats EVERY domain, each from its own
`<windows>/dNN` (`tools/radar_tten_windows.py --grid-prepared` on that
domain's `hierarchy-head/domains/dNN`, or the `gsi_lightning` opt-in's
windows tool, which writes every domain). A window receipt with
`cone_filled: true` is already through the cone-of-silence fill (GSI's
lightning proxy) and the door does not fill it again.

Every window is read by the strict reader: its schema, status, digest and
grid identity must match, the identity is the run's own
(`woof.da.forecast_heating.grid_for_prepared`), and its receipt must state
the window end its directory names. The run report carries a
`radar_heating` block with every window's `lead_class`: `forecast` for a
causal nowcast, `oracle` for frames issued or valid after the start (the
MRMS composite, for one), and `observed` for a Level II window. An
`observed` forced period is an analysis period: the forecast proper starts
when the forced period ends.

A present table binds the restart identity (without the windows path); an
absent table leaves every fingerprint untouched. Refusals (never silent):
a nested run on the single-domain door; a tree domain without windows, a
moving nest (`[relocation]`) or a child not yet running at the attach; a
tile-streamed or batched-ensemble state;
`mp_physics = 0`; a window gridded onto another grid; a missing window or a
`window_minutes` that does not divide `active_minutes`; resuming from a
checkpoint inside the forced period (unless `anchor = "restart"`); any route other than the prepared door
(the table would otherwise be dropped). A multi-card (`[devices]`) run
builds every slot on the first card and hands each card its slab, so the
heating is the one-card heating by construction; the box test that proves
it byte for byte is `tests/test_forecast_heating_gpu.py`.

## Identity-pinned option families

These are real WRF namelist keys that WOOF-ArWen carries as configuration
fields but admits at exactly one value each. The admitted values and their
implementation evidence are listed below. Comparisons with unmodified WRF
Fortran are code verification, not validation against observations.
`validate_run_config` checks configuration admission and refuses other values
before a run starts, and the importer records
each supplied key as *fixed by WOOF-ArWen* (or refuses a non-identity
value). Three Noah-MP keys are the exception, because they reach no
transcribed code at all: `opt_pedo`, `noahmp_output` and
`noahmp_acc_dt` run at any value of their own type, warn once, and are
still recorded as fixed at the pin the run used:

- **MYNN** (`&physics`): `bl_mynn_closure 2.6`, `bl_mynn_cloudpdf 2`,
  `bl_mynn_edmf 1`, `bl_mynn_edmf_mom 1`,
  `bl_mynn_edmf_tke 0`, `bl_mynn_cloudmix 1`,
  `bl_mynn_mixqt 0`, `bl_mynn_output 0`,
  `icloud_bl 1` (`MYNN_PBL_OPTION_IDENTITY`, `woof/config.py`).
  `bl_mynn_mixlength` instead accepts 1 (default) or 2, and
  `bl_mynn_tkeadvect` accepts false (default) or true (QKE advected as
  the `qke_adv` scalar).
  `scalar_pblmix = 1` runs WRF post-PBL local diffusion of
  `nc/ni/nwfa/nifa`; `bl_mynn_mixscalars = 1` runs MYNN plume transport.
  Both default to 0 (the WRF v4.6.1 Registry default; WRF 4.7.x defaults
  `bl_mynn_mixscalars` to 1 and the importer records that divergence when
  a MYNN namelist omits the key). `scalar_pblmix = 1` requires MYNN with
  `mp_physics = 28` and `bldt = 0`. `bl_mynn_mixscalars = 1` mixes the qn
  family under MYNN with `mp_physics = 28` (and then requires `bldt = 0`),
  is admitted as WRF's no-op under a microphysics with no number species
  (`mp_physics` 0, 1, 6), and is refused by name under a scheme WRF would
  mix only in part (8, 9, 10, 16, 18, 50: Thompson's `qni`, WDM6's `qnc`
  and the like; `MYNN_QN_FLAG_SPECIES`, `woof/config.py`).
  Selecting both is refused because WRF disables the former in that pair.
- **Noah-MP** (`&noah_mp`): `dveg 4`, `opt_crs 1`, `opt_btr 1`,
  `opt_run 3`, `opt_sfc 1`, `opt_frz 1`, `opt_inf 1`, `opt_rad 3`,
  `opt_alb 2`, `opt_snf 1`, `opt_tbot 2`, `opt_stc 1`, `opt_gla 1`,
  `opt_rsf 1`, `opt_soil 1`, `opt_pedo 1`, `opt_crop 0`, `opt_irr 0`,
  `opt_irrm 0`, `opt_infdv 0`, `opt_tdrn 0`, `soiltstep 0`,
  `noahmp_output 1`, `noahmp_acc_dt 0` -- each with its evidence line
  in `NOAHMP_OPTION_IDENTITY_EVIDENCE`.
- **RUC** (`&physics`/`&stoch`): `mosaic_lu` and `mosaic_soil` accept 0 or 1,
  default 0; files written for the HRRR suite set both to 1. `flag_sm_adj` accepts 0 or 1, default 0: 1 starts RUC from a
  layer source's soil (GFS, ECMWF, ERA5) as WRF's real.exe does with the same
  setting, scaling the source's water to RUC's levels and drying the top, in
  place of the soil-moisture index conversion. A start from HRRR, RAP or RRFS
  already has RUC's levels and is never adjusted. `spp_lsm 1` is recognised
  and binds its RUC parameter-pattern consumer through the ensemble door,
  with the uncalibrated-spread warning in logs and receipts.
- **Partial sea ice** (`&physics`): files written for the HRRR suite set
  `fractional_seaice = 1` and `seaice_threshold = 271.4`, as NOAA's HRRR does: a
  cell whose ice cover is 0.02 or more has ice and open water at once, and open
  water colder than 271.4 K starts as ice. Elsewhere the defaults are 0 and 100.
- **CLM lake** (`&physics`): `sf_lake_physics` accepts 0 or 1, default 0; files
  written for the HRRR suite set 1.
  `use_lakedepth` defaults to 1 and requires input bathymetry;
  `lakedepth_default` defaults to 50 m. `lake_min_elev` defaults to 5 m
  when lake cells must be derived without an input mask. These lake
  controls are per domain. See `docs/ruc-mosaic-and-clm-lake.md`.
- **NSSL 2-moment parameters** (`&physics`, `mp_physics = 18`): the
  port runs at the WRF v4.6.1 Registry defaults pinned by
  `woof/core/nssl2_contract.py` (`nssl_cccn 0.5e9`, `nssl_alphah 0`,
  `nssl_alphahl 1`, `nssl_cnoh 4e5`, ... `nssl_3moment 0`); tunable
  NSSL parameters are not yet plumbed.
- **Thompson aerosol-aware** (`&physics`/`&domains`,
  `mp_physics = 28`): native `met_em` preparation accepts an analyzed
  `QNWFA`/`QNIFA` pair. The monthly WIF dataset is selected by imported
  `use_aero_icbc .true.`, `wif_input_opt 1`, `num_wif_levels 30`;
  `auto` uses the complete analyzed pair when no source was explicitly
  requested. Receipts identify the source and any ignored analyzed pair.
  Fire emissions and black carbon remain unsupported. The synthetic
  fallback uses `use_aero_icbc .false.`, `use_rap_aero_icbc .false.`,
  `wif_input_opt 0`,
  `num_wif_levels` unused, `qna_update 0`, `wif_fire_emit .false.`,
  `wif_fire_inj` unused, `dust_emis 0`, `grav_settling 0`,
  `scalar_pblmix 0`. WRF *derives* `aer_init_opt` and
  `aer_fire_emit_opt` from the first four of those
  (`Registry.EM_COMMON:2656`, `:2658` are declared `derived`, not
  `namelist`), so they are not WOOF-ArWen settings and are not exposed. The
  activation table `CCN_ACTIVATE.BIN` is a launch prerequisite WOOF-ArWen
  ships, byte-validated on every load -- see [PHYSICS.md](PHYSICS.md).

  "No aerosol IC/BC" means no *ingest lane*, not an empty aerosol field:
  a cold-start mp=28 domain is initialised with WRF's own fallback, the
  synthetic CCN/IN profile `thompson_init` fills, installed once per
  domain by `woof/core/physics.py::initialize_physics`. What is missing
  is any way to *supply* an aerosol field of your own, and any aerosol at
  a specified lateral boundary -- which matters, because that boundary
  policy sweeps the initial field out of the domain in `L/U`. Both are
  quantified in [PHYSICS.md](PHYSICS.md).

### Where the mp=28 aerosol comes from: the WIF climatology or the source's analysis

`mp28_aerosol_source = "analysis"` takes [HRRR's or RAP's own](ANALYZED-AEROSOL-INPUT.md).
The climatology is the way WRF has too: the GLOBAL
monthly water/ice-friendly aerosol climatology
(`QNWFA_QNIFA_SIGMA_MONTHLY.dat`) that WPS routes through metgrid's
`constants_name`. Two keys in `[run]` select it, and nothing else in a
config changes:

```toml
[run]
aer_init_opt  = 1     # WRF's use_aero_icbc = .true. (real.exe derives it)
wif_input_opt = 1     # the use_wif_input package
```

With both set, `initialize_real` reads the dataset, interpolates it to
your grid and your case's valid date exactly as `real.exe` does â€”
metgrid `four_pt` horizontally, `monthly_interp_to_date` temporally
(integer julian-day weighting between month middles), `vert_interp`
linear in `log(p)` onto the dry eta pressure â€” and writes `QNWFA`,
`QNIFA`, `QNWFA2D` and `QNIFA2D`. The nonzero fields are themselves the
signal WRF's `MAXVAL` presence tests
(`phys/module_mp_thompson.F:493/:531`) read to **skip** the synthetic
profile, so nothing downstream needs a new flag.

Nothing else has to be supplied. The grid latitudes/longitudes and the
valid date are derived from the runner's own geometry and the snapshot's
`valid_time`; every real front door (`woof run`, the prepared
single-domain and two-domain runners, the direct HRRR/GFS/ERA5/mapped
routes, nests) passes them for you. There is no per-source branch: the
climatology does not come from the driving model, so the derivation is
identical for every input source.

**Staging the dataset.** It is a fixed 225,443,520-byte external file
that never changes. WOOF-ArWen does **not** redistribute it â€” that is over
PyPI's 100 MB per-file cap and GitHub's 100 MiB blob limit, the same
reason `freezeH2O.dat` is externalized â€” so it joins the same command:

```
woof fetch-tables --wif --wif-only --from /path/to/WRF/run
```

stages it into `~/.woof/wif` after verifying exact size and SHA-256
`2f828eabd96a45f3872390f901240ea2259a1e9a629247010f42ce7a31cc46be`;
`woof fetch-tables --wif` alone downloads the fixed UCAR archive,
decompresses it and verifies the raw bytes before installation. Named
mirrors and offline `--from` copies remain supported. Every forecast chain that
fetches its forcing (GFS, HRRR and the staged sources) acquires this dependency
automatically during fetch when its selected physics needs monthly aerosol. Plan review and dry runs
report the pending dependency without downloading it. `[fetch] wif = false`
disables automatic acquisition and retains the missing-dataset refusal;
`woof fetch --wif` explicitly requests it. Any WRF tree that has ever run
`mp_physics = 28` from climatology already has the file. Precedence,
highest first: `wif_climatology_path` in the config,
`WOOF_WIF_CLIMATOLOGY` (full path), `WOOF_WIF_DATA_ROOT` (directory),
then `~/.woof/wif`. Leave `wif_climatology_path` unset and the staged
copy is found. A path you *name* and that does not exist is an error,
never a silent fall-through to the staged copy.

**If the dataset is absent the run refuses at config load**, by name,
with the acquisition route in the message. It never falls back to the
synthetic profile: that is a different, valid configuration
(`aer_init_opt = 0`) and a silent demotion would leave a run whose
receipt says "monthly climatology" and whose aerosol came from an
analytic curve. `wif_input_opt = 2` stays refused by name â€” it
additionally allocates the black-carbon scalar `qnbca`
(`Registry/registry.new3d_wif:82`), which has no consumer here.

**Importing a WRF namelist that uses it.** The key triple
`&physics use_aero_icbc = .true.` with `&domains wif_input_opt = 1` and
`num_wif_levels = 30` imports; `woof import-namelist` emits the two
`[run]` keys
above and prints which dataset the run will read. Half the triple is
refused, naming which half.

**Demo.** `configs/demos/mp28_wif_climatology.toml` is the two-line
delta against an ordinary 3 km real-data configuration, with the staging
command and the receipt in its header.

**The receipt.** `RealInitResult.aerosol_initialization` carries a
`wif_climatology` entry â€” dataset path, the two month indices and their
weights, the operators used â€” and sets `awaiting_profile_fill` to
`false`.

## Fixed by WOOF-ArWen (WRF has a knob; WOOF-ArWen has one implemented value)

Each of these keys has exactly one implemented value, and it is already
what your run gets: in the TOML the key does not exist at all, so there
is nothing for you to set. Import a namelist that names the pinned
value and it passes; name anything else and the importer says which key
and which value, rather than flipping it behind you. `use_theta_m` is selectable: the engine default is 0, while an imported
namelist uses the Registry default for its WRF line when the key is omitted.

| WRF key | fixed at | where it is pinned |
|---|---|---|
| `non_hydrostatic` | .true. | nonhydrostatic-only |
| `use_theta_m` | 0 (engine default), 1 (experimental) | 0 advances dry potential temperature; 1 advances moist potential temperature, theta times (1 + Rv/Rd times water-vapour mixing ratio). Physics receives dry theta under both choices. History T is dry theta minus 300 K and THM is the selected prognostic minus 300 K. Set the scalar in shared TOML or Python, or in the WRF namelist. An omitted namelist value uses its WRF line default (3: 0; 4: 1), named in the import report. `run --wrfinput` obtains the line from the input TITLE; `import-namelist` accepts `--wrf-version`. Matching option-1 inputs retain native THM and moist boundary fields. Both choices use fast numerics by default. See [WRF inputs](WRF-INPUTS.md#use_theta_m-on-the-wrf-doors) for input requirements and the scoped strict proof. |
| `isfflx` | 1 | surface fluxes on |
| `sf_lake_physics`, `mosaic_lu/soil` | 0 (default), 1 | CLM lake columns and RUC weighted land-use/soil parameters; lake bathymetry and mosaic source fractions must be supplied |
| `solar_generation` | `"almanac"` (default), `"wrf_480"`, `"wrf_461"` | woof key, `[shared]`: where every scheme takes the sun from (radiation, terrain slopes, albedo, urban, Noah-MP, the per-step sun). `almanac` is the Astronomical Almanac's low-precision formula, right to 0.01 degree, with a solar constant of 1361 W m-2 over the square of its distance. `wrf_480` is WRF 4.8's circular orbit from a fixed 22 March with 1370 W m-2: its sun stands up to 1.1 degrees too far south or north (1.0 too far south in early October, about 1.5 % of noon sunlight at 40 N) and is 0.7 % too strong; it is the default of a strict run, of `[physics] mode = "exact"`, and of an imported WRF namelist that names WRF 4.8 or later (an earlier release runs `wrf_461`; a namelist that names none runs the default, as it does every other correction). `wrf_461` is WRF 4.6.1's (julian minus 1, coefficient 0.04089). Goddard, CAM and FLG take the same sun, position and strength; the GFDL Eta scheme carries NCEP's own almanac sun (`ZENITH`). A restart refuses a changed value. |
| `fogdes_version` | `"wrf_481"` (default), `"wrf_471"` | woof key, `[shared]`, read only with `grav_settling` 1 or 2: which generation of WRF's fog-droplet settling in the PBL pass (`module_bl_fogdes.F`) runs. `wrf_481` is WRF v4.8.1's upwind flux: each interface settles the cloud water of the layer above it. `wrf_471` keeps the two-layer mean of WRF v4.6.1 through v4.8.0. A WRF namelist whose `wrf_reference` predates 4.8.1 selects `wrf_471`, and so does an older real.exe input. Both match their WRF release word for word in exact mode on CUDA and Metal (woof/data/fogdes/oracle, tests/data/oracles/fogdes_wrf481). A flip is refused on restart; older headers without the key mean `wrf_471` |
| `noahmp_snow_age` | `"wrf_470"` (default), `"wrf_461"` | `[shared]` selects snow-aging call placement for Noah-MP (`sf_surface_physics = 4`). The default calls SNOW_AGE and SNOW_AGE_GLACIER before testing COSZ, as WRF v4.7.0 and v4.7.1 do. Solar calculations remain inside the daylight branch. `wrf_461` explicitly reproduces daylight-only aging. This does not select the complete Noah-MP 5.1.2 model. Ordinary namelist imports retain the corrected default; an explicit physics-selector comment preserves reproduction. Restart refuses a flip, including an old header without the key resumed under the corrected default. BATS albedo remains refused because SNOWALB_BATS and SNOWALB_BATS_GLACIER are not implemented. |
| `mynn_sfclay_variant` | `"wrf_461"` (global default), `"gsl_wrf39"` | woof key, `[shared]`: which generation of the MYNN surface layer (`sf_sfclay_physics = 5`) runs. `wrf_461` is WRF v4.6.1 `module_sf_mynn.F`. `gsl_wrf39` uses the GSL WRF 3.9 fork's 5-pass secant z/L search, 5 Ri / 8 Ri fallback, cap and Richardson clamp at 50, thermal log numerators and psih lower limit. Imports named `hrrr_wrf.nl` or `hrrr_wrf.nl.*`, newly authored HRRR recipes, and shipped HRRR templates select `gsl_wrf39` explicitly. Other requests retain the global default. Explicit TOML selections are preserved, and a flip is refused on restart. This does not claim exact HRRR forecast parity |
| `ruc_soilprop` | `"wrf_45"` (default), `"wrf_461"` | woof key, `[shared]`: which WRF lineage's LSMRUC SOILPROP sets soil-water diffusivity and hydraulic conductivity. `wrf_45` (WRF v4.0-4.5, also the operational RAP/HRRR branch) normalises both by the moisture above the residual, (theta - qmin)/(theta_sat - qmin), with mineral conductivity 2.0 at every quartz fraction. `wrf_461` (WRF v4.6.1) uses total moisture over porosity and 3.0 below 20 percent quartz; in dry soil its water diffusivity is 2.5 to 8 times larger, measured to raise a 3 km afternoon top soil level from 0.161 to 0.187 m3/m3 in one hour from the levels below. Select it by name for WRF v4.6.1 parity. Every RUC configuration changes answers with this key; a flip is refused on restart |
| `thompson_version` | `"wrf_461"` (default), `"wrf_39_noaa"` | woof key, `[shared]`: which generation of the aerosol-aware Thompson microphysics (`mp_physics = 28`) runs. `wrf_461` is WRF v4.6.1's. `wrf_39_noaa` is the operational WRF 3.9 fork's (NOAA-EMC/HRRR v4.1.21): graupel intercept from graupel content and supercooled rain, non-increasing downward; ice-to-snow size 200 microns; graupel density 500 kg/m3; the fork's rain-number, ice-number, ice fall speed, nucleation, sublimation and melting rules, surface CCN emission recomputed from the analyzed lowest-level number at each domain start, and its own lookup tables, acquired before first use into `WOOF_THOMPSON_FORK_TABLE_ROOT` or `~/.woof/tables/thompson-wrf39-noaa`. A fresh cache downloads the four `thompson-wrf39-noaa-*` release assets (330 MiB, from this version's release, then from v2.8.7, the first to carry them); when no release answers it builds the unmodified, hash-pinned public Fortran source using GNU Fortran and a pinned portable libc on Linux x86-64, or an installed WSL Ubuntu distribution on Windows, for which `gfortran` and `dpkg-deb` are required. `woof fetch-tables --thompson-fork --thompson-fork-only` acquires the same set explicitly. A run that does not select `wrf_39_noaa` never reads or acquires it. Offline, add `--from DIR` or set `WOOF_THOMPSON_FORK_TABLE_SOURCE_ROOT`; a pinned mirror can use `WOOF_THOMPSON_FORK_TABLE_ASSET_URL_BASE`. Every file must match the existing size and SHA-256 pins. Configuration preview declares those pins and defers acquisition and validation to execution. Refused with `mp_physics = 8`; a flip is refused on restart |
| `thompson_fork_snow_fall` | `"blend"` (default), `"wrf_39_noaa"` | woof key, `[shared]`, read only with `thompson_version = "wrf_39_noaa"`: how melting snow falls. `blend` uses the rain-share blend (WRF v4.6.1, and the fix the fork carries commented out). `wrf_39_noaa` is the fork's live form, a 1.5 boost above 0 C and a speed divided by (T - 273.15) just above +0.1 C, singular there. It is what the operational model integrates: the HRRR namelist importer, the shipped mp28 HRRR recipes and a configuration whose `[fetch] source` names an operational-fork model (hrrr*, rap*) under the fork generation on every domain select it at load when the key is omitted; a written value is kept, and the generic default stays `blend` |
| `bl_mynn_version` | `"wrf_461"` (default), `"gsd_41"` | woof key, `[shared]`: which generation of the MYNN boundary layer runs. `wrf_461` is WRF v4.6.1 `module_bl_mynn.F`. `gsd_41` ports the GSD MYNN v4.1 surface vapour flux, mixing length option 2, cloud block and radiation merge, mass-flux block, TKE predictor and water tendency conversion. Mixing length option 1, cycled initialization and closure 2.5 remain unported (`docs/dev/mynn-gsd41.md`). The named `hrrr_wrf.nl` importer, explicit HRRR recipes and the fork budget spelling `bl_mynn_tkebudget` select `gsd_41`. Requires the legacy RRTMG pair for radiation and `bl_mynn_mixscalars = 0`; refused with `spp_pbl = 1`. A flip is refused on restart |
| `bl_mynn_gsd41_unsquared_qtke` | false (default), true | woof key, `[shared]`: true takes the `gsd_41` option-2 mixing length's TKE conversion as written, 0.5*q without the square (v4.1.21 `module_bl_mynn.F:995`); false takes 0.5*q**2, as that file's option 1 and every later generation do. Read only under `bl_mynn_version = "gsd_41"`, `bl_mynn_mixlength = 2` |
| `mynn_column_mass` | true (default), false | woof key, `[shared]`: MYNN's vertical transport keeps the column's water. Under `bl_mynn_version = "gsd_41"` the diffusion and plume fluxes of TKE, heat, water and momentum carry the air density, which the fork leaves out (a 2 h May afternoon forecast at 3 km lost 30% of its surface evaporation); under `"wrf_471"` and `"wrf_480"` water returns to mixing ratio with the dry-air factor the solve conserves. `"wrf_461"` closes and does not read it. Correct-mode finding MY2. False is each source's own arithmetic, on every route; `GPUWM_WRF_EXACT=1` runs it false. |
| `mynn_fill_heat_once` | true (default), false | woof key, `[shared]`: MYNN's moisture repair heats its layer once. Where mixing leaves negative cloud water, ice or snow, the repair fills it from the layer's vapour and adds the latent heat. WRF 4.6.1 adds that heat to the liquid-water potential temperature and then builds potential temperature from it and the filled cloud water and ice, which carry the same heat again. True builds potential temperature before the repair, as NCAR/MYNN-EDMF v6.1.0 does (commit e4476911). Read under `bl_mynn_version = "wrf_461"` and `"gsd_41"`; `"wrf_471"` and `"wrf_480"` keep their own order and a run names the finding as uncorrected. Correct-mode finding MY3. False is WRF 4.6.1's arithmetic and resumes checkpoints written before 3.0.18; `GPUWM_WRF_EXACT=1` runs it false. |
| `gf_closed_column` | true (default), false | woof key, `[shared]`: Grell-Freitas (`cu_physics = 3`) closes the heat and water of its column. WRF 4.8.0's scheme cools the melting layer by the heat that melts the precipitation formed as ice without giving the heat that froze it, hands ice to the model with the heat of a liquid, and adds the heat of a loss of wind energy that is never taken from the wind; the column of an 11 h, 12 km May forecast was short by 15 W m-2 of 225 on the area mean. True closes all three and gives each model layer the heat and water the scheme booked for it (the scheme's layers are not the model's). With `cu_gf_version = "wrf_461"` it also takes the evaporated rain off the rain at the ground, where WRF 4.6.1 adds it. Grell-Devenyi (`cu_physics = 93`) reads it too: WRF divides the change of a layer by the air of the layer below it, starts the downdraft with heat taken from nowhere and reports more rain than its updraft loses; on 1,692 real 12 km columns that made 6 to 11 % of its heating and lost 4 to 7 % more water than it rained. Grell 3D (`cu_physics = 5`) has the same faults and also gives its detrained cloud water a second time as vapour; its own smoothing over neighbouring columns stays, and leaves about 5 % of its rain unmatched. Correct-mode GF1; off is WRF's, which `mode = "exact"` and strict numerics use |

| `ruc_irrigation` | `"wrf_461"` (generic default), `"wrf_45"` | woof key, `[shared]`: `wrf_461` preserves WRF v4.6.1's root-layer relaxation under `mosaic_lu = 1`. `wrf_45` uses the operational WRF v4.0-4.5 crop-fraction floor, gated on leaf area, with or without mosaic land use. The operational HRRR namelist importer, the shipped HRRR configuration recipes and the HRRR suite (`thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1`) written by `woof domain` from any source explicitly select `wrf_45`. An HRRR data source alone does not select it. A named change is refused on restart |
| `ruc_qvg_cold_start` | `"wrf"` (default), `"air"` | woof key, `[shared]`: how LSMRUC starts the ground vapour and condensate when the run starts without them. `wrf` (public WRF) starts QCG from the lowest-level condensate and QVG from saturation at the skin times moisture availability. `air` (the operational RAP/HRRR branch's fallback; that branch cycles QVG) starts an invalid QVG from the lowest-level vapour with no ground condensate; because SOILTEMP carries the old QVG as vapour storage it pulls the skin toward the air's dewpoint on the first steps, measured 2.7 K colder after 20 steps on a moist test column and -0.013 to +0.018 K of 2 m dewpoint on a 3 km cut of an operational-HRRR start. Read only on a cold start; a flip is refused on restart. `woof domain`, `woof physics-catalog --into` and a `woof downscale` child moved onto RUC write `air` for a RUC suite whose file states no form (no source carries the ground vapour, so every RUC forecast cold-starts it, and the public-WRF form dropped the land skin 3.5-4 K on the first step over dry soil); an imported WRF namelist, or a file already on RUC that states no form, keeps `wrf` |
| `ruc_2m_diagnostic` | `"flux"` (default), `"log_profile"` | woof key, `[shared]`: how RUC's SFCDIAGS_RUCLSM writes T2, TH2 and Q2. `flux` is public WRF's flux form. `log_profile` adds the block the operational RAP/HRRR branch carries and no public WRF has: where the air is warmer or moister than the surface, T2 and Q2 follow a logarithmic profile between the surface and half the lowest layer, with no saturation cap. Its final surface-driver bound limits Q2 to 1.05 times the lowest-level vapour mixing ratio over both land and water; `flux` applies that bound to land only. Measured at night on a 3 km cut of an operational-HRRR start: T2 0.33 to 0.36 K lower and 2 m dewpoint 0.01 K lower than the flux form, where the operational model's own files match the flux form's T2 within 0.04 K. HRRR's own 2 m temperature is nonetheless the `log_profile` block: where the lowest level is warmer than the skin, the block computed from HRRR's own skin, lowest-level temperature and lowest mass level height gives HRRR's TMP:2 m to a median within 0.01 K over the sea and 0.025 K over land (HRRR 14 Dec 2026 15Z, f00-f03, off and over Washington and Oregon; `tests/test_ruc_2m_log_profile_matches_hrrr.py` repeats it on 24 of those columns from HRRR's f01 file), so the match above is between two different land states. `flux` stays the default; a file that wants HRRR's own 2 m values writes `log_profile`. A flip is refused on restart |
| `ruc_snow` | `"wrf_461"` (generic default), `"wrf_45"` | woof key, `[shared]`: `wrf_461` preserves WRF v4.6.1 snow conductivity, cover, albedo and melt. `wrf_45` selects the operational WRF v4.0-4.5 set: conductivity 0.265 W/m/K, depth-based cover without the final rebuild, fresh-snow albedo from depth on the ground, a melt cap independent of the step, capped bottom melt and cover-weighted bookkeeping. SNOWFALLAC stays in millimetres. The two differ most over thin melting snow: WRF v4.6.1 holds the ground under it at 0 C and averages that into the whole cell on every step, so the cell cools far more than its snow cover explains, and more the shorter the step (one real column, 4.4 mm of snow, 8 % cover, 6 h: skin +0.18 C at a 12 s step and +1.00 C at 300 s, bare ground +1.04 C; `wrf_45` gives +0.83 and +0.84 C; WRF's and NOAA's own Fortran give the same numbers). The operational HRRR namelist importer, `woof domain` with an HRRR source and the shipped HRRR configuration recipes write `wrf_45`. Since 3.0.19 `woof domain` writes it for the HRRR suite (`thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1`) from every source and says so, as do `woof physics-catalog --into` and a `woof downscale` child that move a file from another land model onto that suite; `ruc_snow = "wrf_461"` in `[shared]` brings back WRF v4.6.1's. Any other imported WRF namelist keeps `wrf_461`. A hand-written file that omits the key takes `wrf_45` too when its `[fetch] source` is HRRR and every domain runs RUC, since the start is HRRR's own snow and the soil under it; write `ruc_snow = "wrf_461"` to keep WRF v4.6.1's. Through 3.0.15 such a file ran `wrf_461` (on the Arctic front of 18 Dec 2025, 2.5 km, 2 m temperature came out about 1 F warmer behind the front than with HRRR's snow). The full raw HRRR namelist still refuses unported controls; the automatic selections apply to supported resolved imports. A named change is refused on restart |
| `ruc_snow_closure` | `false` (default), `true` | woof key, `[shared]`, experimental, RUC only (`sf_surface_physics = 3`): the snow energy closure. Off, RUC is the WRF transcription `ruc_snow` names, in which a snow cell's grid-mean skin can be above 0 C (the snow-free part of the cell, and a thin pack merged with warm soil), as in operational HRRR. On, a cell has one skin under fractional snow optics, the snow and soil temperatures are solved together with the skin held at or below the melting point while snow lies, melt takes its energy from the surface balance, canopy interception and SWE are kept in binary64 (`ruc_swe_lo` carries the remainder and is in the checkpoint), and a start cell with snow mass but no depth, or depth but no mass, is made consistent. It changes the forecast, for the better in one of two regions: 2 m temperature mean absolute error, start 19 Dec 2026 12Z, 3 km, on top of `ruc_snow = "wrf_45"`, off and then on: southern Quebec and Ontario from ECMWF, 21Z 1.70 and 1.44 F (62 stations), 00Z 3.29 and 2.69 F (61); southern Norway and Sweden (49 stations), 18Z 2.53 and 2.97 F from ECMWF, 3.20 and 3.98 F from GFS. Refused by packed ensembles. A named change is refused on restart |
| `vinterp_ground_floor` | `true` (default since 3.1), `false` | woof key, `[shared]`; WRF has no such key: how a source on isobaric levels is placed just above the ground, at the start and on every boundary frame. real.exe averages two parabolas, and near the ground these run through the source's below-ground levels and through its 2 m value. With the ground a few hPa under a source level and an inversion between them, they overshoot every value the source holds: a 3 km start from ECMWF open data over Hokkaido (20 Dec 2026 12Z) had air at -59 C at 800 hPa where ECMWF has -18 C. With `true`, a level the source places below the ground stays out of the stencil of a model level above it, a ground value close under a source level stays out of the stencils above that level, and a model level whose parabola uses the ground value stays between the two values around it. That holds below the source's ground too, in a valley the source does not resolve. Rain, snow, graupel and hail, which such a source does not give at the ground and real.exe sets to zero there, keep the value of the source's lowest level above the ground down to it: a GFS start had 17% of them in the lowest layer, and none in valleys below the source's ground. The lowest four levels and model-level sources are unchanged. `false` is real.exe's placement, which strict numerics and `physics.mode = "exact"` always use |
| `sf_urban_physics` | 0 (default) | 1 single-layer urban canopy, 2 BEP, 3 BEP+BEM; requires Noah or Noah-MP; mosaic admits only option 1 |
| `urban_water_balance` | `"wrf_480"` (default), `"wrf_471"` | woof key in `[shared]`, read with `sf_urban_physics = 1`, including Noah mosaic. `wrf_480` removes the roof, wall and ground rain-positive storage clamps, so weak rain can accompany net evaporation. `wrf_471` explicitly reproduces the older clamps. Both retain the `rho_air/1000` conversion and zero/cap bounds. This selects the WRF 4.8 water-balance change only; it does not select vegetation or tree physics. A public WRF namelist keeps the corrected default because it carries no source-version selector; the woof extension `&physics urban_water_balance` can select a generation explicitly. A generation change refuses an SLUCM restart, including an older header that omitted the key. |
| `urban_ucm_generation` | `"wrf_471"` (default), `"wrf_480"` | `[shared]` numerical generation for `sf_urban_physics = 1`. The 4.8 arm adds vegetated canyon ground, moisture/root uptake, ground temperature and canopy flux feedback. It carries eight additional restart fields. A generation change refuses an incompatible restart. Qualification limits are stated in the port report |
| `urban_treeoption`, `urban_ttscheme` | -1 (table), 0, 1 | `[shared]` overrides for WRF 4.8 URBPARM TREEOPTION and TTscheme. TREEOPTION=1 activates the vegetation/tree solve. TTscheme=0 diagnoses tree temperature; 1 carries prognostic temperature. TS_SCHEME=2 with TREEOPTION=1 is refused because the source omits vegetated-ground heat/water calculations and reads undefined exchange coefficients |
| `urban_fvg` | -1 (table), 0.0 through 1.0 | `[shared]` vegetated ground fraction for WRF 4.8. FVG alone does not activate the TREEOPTION=1 solve. Changing it refuses an incompatible restart |
| `urban_table_dir` | empty (bundled pinned tables) | `[shared]` directory of explicit URBPARM tables for the selected generation. Table hashes and packed coefficients bind restart identity; custom tables use the same parser and bounds checks. The first-level height admission reads the selected tables |
| `sf_surface_mosaic`, `mosaic_cat` | 0, 3 | Noah land-use tiles; enabled only at 1, positive tile count; requires LANDUSEF; urban option 1 runs per tile; urban options 2 and 3 are refused as in WRF |
| `mosaic_urban_canopy` | "dominant" | woof key, per domain: where mosaic runs urban option 1. "dominant" is WRF's rule (only cells whose dominant category is urban); "every_tile" also runs the town tiles of mostly rural cells at their own land-use weights, sharing the URBPARM urban fraction of the largest urban tile's type; needs `sf_surface_mosaic = 1` and `sf_urban_physics = 1` |
| `urban_param_file` | "" (default, off) | woof key, per domain: a NetCDF on this domain's own mass grid carrying WPS's `URB_PARAM(132)` gridded urban morphology. This can be a `woof-buildings.v1` product, a `geo_em` or a `met_em`. The urban scheme reads it as WRF 4.7.1's real.exe and `urban_var_init` do: LP/LB/HGT (91, 95, 94) for all options, MH/STDH/LF (92, 93, 96-99) for option 1 (the SLUCM's NUDAPT arm, bitwise WRF), HI (118-132) for options 2 and 3. Urban columns with `HGT_URB2D <= 0` fall back to the URBPARM table. A file `FRC_URB2D` replaces the route's urban fraction after real.exe's 0.9 fill. A product without one keeps the route's. Refused: `sf_urban_physics = 0`, `urban_ucm_generation = "wrf_480"`, mosaic with option 1, another grid, non-finite values on urban columns with `HGT_URB2D > 0`, columns real.exe would reclassify to urban (`FRC_URB2D >= 0.5` on a non-urban category: not reproducible after the land surface is built), and option-1 morphology on which WRF's arm is non-finite. The NUDAPT sector uses the column's own `ATAN2(U1, V1)` where WRF reads an undefined `ATAN2(U10, V10)`. Bound into the restart identity by the file's sha256. See [BUILDINGS.md](BUILDINGS.md#using-it-in-the-urban-schemes-urban_param_file) |
| `use_mp_re` | 1 | microphysics effective radii reach radiation per WRF's scheme table |
| `o3input` | 2 | CAM climatological ozone (RRTMG spectra) |
| `ghg_input` | 0 | analytic year-formula trace gases (no CAMtr reader) |
| `cldovrlp` | 2 (default), 1, 3, 4, 5 | how WRF's own RRTMG overlaps the clouds of a column: 1 random, 2 maximum-random, 3 maximum, 4 exponential, 5 exponential-random. RTE+RRTMGP draws 2 only and refuses the others. A change is refused on restart |
| `idcor` | 0 (default), 1 | the decorrelation length of `cldovrlp` 4 and 5: 2500 m, or one that follows the latitude and the day; read by no other overlap |
| `gwd_opt` | 0 (3 in files written for the HRRR suite) | no gravity-wave drag; 3 is HRRR's GSL drag suite |
| `shcu_physics` | 0 | no shallow cumulus |
| `cu_rad_feedback` | .false. (default), .true. | per domain: that domain's Kain-Fritsch or Grell cloud reaches its own radiation |
| `kf_edrates` | 0 | no KF rate diagnostics |
| `tmn_update` | 0 or 1 | WRF 4.6.1 daily/deep-soil update; 1 requires `lagday=150`; carries TMN, TLAG, TYR, TYRA, TDLY, NYEAR and NDAY through restart |

`sst_update=1` cycles a prescribed analysis stream at source valid times.
The WRF-input door reads the standard `wrflowinp_dNN` auxinput4 file for each
domain. Other doors take `[physics] surface_analysis` as an absolute path to a
Rust-prepared `manifest.json`. Prepare that manifest with:

```sh
python -m woof.surface_analysis --grid wrfinput_d01 \
  --input oisst=analysis-1.nc --input oisst=analysis-2.nc --out surface
```

The packaged `woof/data/surface_analyses.json` declares OISST, GHRSST L4,
GLSEA lake temperature, OSI SAF concentration and WRF lower-boundary rows.
`--table` accepts another table using the same schema. The Rust reader applies
CF packing and missing values, converts the declared units, and remaps to the
destination grid with a bounded nearest neighbour. Missing cells preserve their
initial or previously valid value. Land is untouched; a lake owned by
`sf_lake_physics=1` keeps its prognostic temperature and ice.

This is an analysis-forcing arm, selected by WRF's existing switch. It holds
the latest available valid time, never uses a future analysis, and refuses an
expired stream. It does not reproduce WRF's temporal interpolation or all of
auxinput4's vegetation, snow and albedo fields. Sea-ice concentration can change
within initialized open water. Changing an ice-covered fraction requires its
saved ice-component temperature and matching albedo blend, which this stream
does not carry. Crossing the water/ice category threshold is
refused because the land model's soil and vegetation parameters would remain
stale. SST skin and mixed-layer ocean evolution belong to their separate ports.

| `kf_edrates` | 0 or 1 with `cu_physics=99` | publish KF entrainment/detrainment profiles and convective timescale |
| `sst_update`, `sst_skin`, `tmn_update` | 0 | single-analysis case runs |
| `use_aero_icbc` | .false. | imported `.true.` with `wif_input_opt 1` selects the monthly WIF dataset |
| `use_rap_aero_icbc` | .false. | `.true.` selects analyzed QNWFA/QNIFA initial and lateral values, with operational monthly surface emissions; see [analyzed aerosol inputs](ANALYZED-AEROSOL-INPUT.md) |
| `wif_input_opt` | 0 | synthetic fallback identity; the imported monthly WIF route accepts value 1 with `num_wif_levels = 30`. Value 2 requires unimplemented black carbon. At 0, `num_wif_levels` is inert. **WRF's `real.exe` FATALs `mp_physics = 28` at this value** (`dyn_em/module_initialize_real.F:2734-2736`) while WOOF-ArWen runs it, taking WRF's own internal fallback â€” the synthetic CCN/IN profile `thompson_init` installs â€” as the aerosol initial condition. So a WOOF-ArWen mp=28 run and a WIF-initialised WRF mp=28 run are **not** directly comparable; see D9a/D9b in [PROVENANCE.md](../../PROVENANCE.md) |
| `qna_update` | 0 | no auxiliary `wrfqnainp` input stream |
| `wif_fire_emit`, `wif_fire_inj` | .false. / unused | no biomass-burning aerosol emission inventory |
| `dust_emis` | 0 | no non-chem dust source; `nifa2d` stays exactly zero, matching `thompson_init` |
| `grav_settling` | 0 | 1 Duynkerke fog settling; 2 FogDES canopy deposition and settling. Both use the shared surface/PBL paths for all native PBL schemes. The surface pass requires MMINLU `USGS` or `MODIFIED_IGBP_MODIS_NOAH`; with `sf_sfclay_physics=0` only the land-use-independent PBL pass runs. Native WRF disables the separate pass under MP 28 and 29 (`share/module_check_a_mundo.F:2474-2487`); a nonzero request there is refused by name. `fogdes_version` picks the PBL settling flux (below) |
| `kfeta_trigger` | 1 | KF-eta trigger: 1 vertical velocity; 2 moisture-advection temperature perturbations; 3 relative humidity. Values 2/3 require `cu_physics=1`; other cumulus schemes do not consume them. Trigger 2 retains the real RQVFTEN forcing and adds its native horizontal/vertical prepass (`phys/module_cu_kfeta.F:254-398,991-1017`) |
| `interp_method_type` | 2 | SINT nest interpolation only |
| `input_from_file` | .true. | per-domain real init is the T branch. WRF's Registry default is .false. (a nest started from its parent's fields); an omitted key or a nest left out of the list runs .true. here and the import warns |
| `&stoch` selectors (`sppt`, `skebs`, `spp`, `spp_conv`, `spp_pbl`, `spp_lsm`) | 0 | connected consumers run with `uncalibrated spread, WRF default amplitudes` in logs and receipts; SPP requires GF, WRF MYNN or RUC as appropriate. All-off controls preserve ordinary forecast bytes. `rand_perturb` and the boundary switches refuse because their missing runtime consumers would leave requested fields unperturbed. WRF-Solar EPS (`multi_perturb = 1` with `pert_farms`, `pert_deng`, `pert_thom`, `pert_cld3`, `pert_mynn`, `pert_noah` and their factors) imports to `[shared]` keys; each switch needs its scheme (`swint_opt = 2`, `shcu_physics = 5`, `mp_physics = 8/28`, `icloud = 3`, `bl_pbl_physics = 5`, `sf_surface_physics = 2` without `sf_surface_mosaic`) and is refused by name otherwise. Member `m` runs `nens = cfg.nens + m`. The ensemble also accepts `perturbation = {kind = "uniform-wind", amplitude = 0.5}` in m/s, labelled as an illustrative engine IC amplitude. See [stochastic import](../ensemble-wrf-stochastic-import.md) |

KF's trigger is global across a domain tree. The planner offers
`thompson-mp8-ysu-mm5-noah-kf-trigger2-rte-rrtmgp-v1` and
`thompson-mp8-ysu-mm5-noah-kf-trigger3-rte-rrtmgp-v1` as explicit variants
of its shared default template. Every domain must resolve the same trigger.
Imported WRF cases also retain the global value. Kept native-call replay
counts and the rerun command are in `woof/data/fog_kfeta/verification.json`;
the capture format and limits are in `tools/fog_kfeta_wrf471/README.md`.

Fog settling 1/2 are explicit opt-ins and keep default 0. Their measured
complete YSU stage plus added fog surface pass costs 1.2717x and 1.3431x
YSU without settling. KF triggers 2/3 cost 0.8193x and 1.0417x trigger 1's
complete CU stage. These are 299 interleaved steps after excluding the
first step from each one-hour real forecast, on one RTX PRO 6000 card.
Costs depend on the case. `woof/data/fog_kfeta/stage-ratios.json` records
the measurement; `native-profile.json` beside it records the added native
REAL32 surface/PBL calls. Their CPU cost is 3.315% and 4.096% of native
YSU; those CPU percentages are separate from the measured GPU costs.

Init-side constants frozen at the WRF reference behavior (no namelist
counterpart is honored): base-state `iso_temp = 200 K` and
`base_lapse = 50 K` (`woof/ingest/real.py`), `p00 = 1e5 Pa`,
turbulent Prandtl number 1/3, Smagorinsky K cap `10*sqrt(dx*dy)`, and
the whole real.exe vertical-interpolation policy set
(`lagrange_order 2`, `extrap_type 2`, `t_extrap_type 2`,
`zap_close_levels 500 Pa`, `force_sfc_in_vinterp 1`,
`use_levels_below_ground/use_surface .true.`), pinned by the
preprocessing provenance contract. `sfcp_to_sfcp` is the one
real-init policy that is a knob (`[case_data]`, and `false` is
fail-loud unimplemented).

One exception to that set, on by default: a source on terrain-following
model levels (any source whose PRES on some level varies over the domain
by more than 1 Pa, such as native HRRR) is assembled with
`zap_close_levels 0 Pa` and `force_sfc_in_vinterp 0`, so every source
level above the ground reaches the vertical operator. real.exe's two
removals were written for isobaric input; on native HRRR they removed
HRRR's model levels 1 and 2 (about 10 and 38 m up) and drew the start's
lowest levels on a line from the 2 m value to HRRR's level 3, which
started those levels too cool (HRRR 14 Dec 2026 15Z, a 3 km Pacific
Northwest domain: the three lowest levels 0.29 / 0.26 / 0.18 K cooler
than HRRR's own column over the sea and 0.82 / 0.63 / 0.35 K over land,
medians; with the exception, within 0.06 K). Where the mapped surface
pressure lies closer to the source's lowest level than half the source's
own distance (a packaged profile maps the two by different rules, and over
steep ground they can meet), the surface level is assembled at that
distance, recorded as `lowest_level_gap_fraction`; the start's surface
pressure does not change. An isobaric source (HRRR and
RRFS pressure levels among them, also when a roster member's anomaly has
scaled its PRES with the surface) keeps real.exe's assembly: there the
removals drop levels the source extrapolated below the ground. Exact
mode keeps real.exe's assembly for every source: `physics.mode =
"exact"`, which in a WOOF-ArWen configuration is every correct-mode key (see
Correct mode) set to `false`, and a strict `GPUWM_WRF_EXACT=1` process
forces it. The start records which assembly it used in
`vertical_column_assembly` (`woof.ingest.real.source_column_assembly`).
The chemistry start and boundary (`chem_sources`, for example HRRR smoke or
CAMS) and the donors of a recentered ensemble follow the same rule: a source
on model levels keeps every level above the ground, an isobaric one and exact
mode keep real.exe's assembly.

## TEMPO and Thompson graupel-hail numbers at the start and the boundary

TEMPO (`mp_physics = "tempo"`) carries a number beside each of its cloud,
rain, ice and graupel masses, and a volume for graupel. Few analyses hold
them: native HRRR has cloud, ice and rain numbers on most of its cells,
HRRR's pressure levels have none, and neither has a graupel number. TEMPO's
first call sizes a mass with no number at its own limits: cloud droplets
100 um across, which rain out, 1 mm rain, 5 um ice and 5 mm graupel. On the
lateral boundary the mass entered the same way on every step.

From 3.0.16 the start and every forcing frame give such a mass a number, and
the boundary carries the numbers and the graupel volume. A number the source
published is kept.

- cloud, rain and ice take WRF's `make_DropletNumber`, `make_RainNumber` and
  `make_IceNumber`, as real.exe gives them to Thompson
  (`module_initialize_real.F`; NOAA's TEMPO driver does the same);
- graupel takes the size TEMPO gives it from its mass alone (median 0.8 mm
  at 1e-8 kg m-3, 2.8 mm at 1e-5), at 500 kg m-3.

Thompson graupel-hail (`mp_physics = 38`), which also carries a graupel
number and volume and which real.exe leaves at zero too, is treated the same
way, by its own graupel relation: the one WRF's Thompson module uses for a
host without them (median 1.1 mm at 1e-8 kg m-3, 8.6 mm at 1e-3), at
400 kg m-3. Its first call left all graupel with no number at its largest
size, 25.4 mm hail at 800 kg m-3, in a storm's core and in a trace alike. Its
first frame's reflectivity is drawn from these numbers; it was blank.

Morrison with aerosols (`mp_physics = 40`) starts and is forced as Morrison
(`mp_physics = 10`) is, and its cloud water also starts with 250 droplets per
cm3, the number the scheme itself holds without an aerosol source
(`module_mp_morr_two_moment_aero.F`, `NDCNST`). CAM 5.1 Morrison-Gettelman
(`mp_physics = 11`) starts with the same droplet, rain, ice and snow numbers.

This is correct-mode key `hydrometeor_handover_numbers`, on by default. With
it `false` in `[shared]` both schemes start at real.exe's zeros.

TEMPO gives a column with no aerosol its own profile, and then overwrites it
on the same call. From 3.0.16 such a column keeps the profile, unless every
correct-mode key is `false`.

A preparation made by 3.0.15 or earlier holds no boundary numbers: starting a
forecast on it is refused with the command that prepares it again. A
prepared forecast that was checkpointed by an earlier release goes on from its
checkpoint, which holds them (PREPARED-RESTART.md, "After an upgrade").

RCON (`mp_physics = 29`), aerosol-aware Thompson with a lognormal cloud, is
one of the three schemes real.exe itself seeds (`module_initialize_real.F`
names THOMPSON, THOMPSONAERO and RCON). From 3.0.17 its start and every
forcing frame give a cloud, rain or ice mass with no number real.exe's
number, in every mode, exact included, and its boundary carries them; until
then every such mass started and entered with none. Its first frame's
reflectivity stays WRF's initial zero: RCON fills it inside its own step. A
preparation made for it by 3.0.16 or earlier is refused at a start with the
command that prepares it again.

## Sub-grid terrain drag

`topo_wind` accepts 0, 1 and 2; `gwd_opt` accepts 0, 1 and 3. Both default
to 0; files written for the HRRR suite set `gwd_opt = 3`. They are selected in
`[shared]` or on a domain and imported from WRF namelists. See [Terrain drag](TERRAIN-DRAG.md) for the schemes, required
WPS geography and preparation command.

## Hex atmosphere + MPAS-Ocean (X1, experimental, opt-in)

- `--ocean-mode mpas-ocean`, with:
  - `--mpas-ocean-init FILE`: the coupled ocean from `python -m woof.hex.mpas_ocean.global_init_v842`.
    The file carries its cell map (`woofAtmosphereCell`, `woof_atmosphere_n_cells`). An init without a
    map is taken as the uncut atmosphere mesh.
  - `--mpas-ocean-namelist FILE`
  - `--coupled-ocean-seconds S`: the window, default 1800. The atmosphere dt and the ocean's
    `config_dt` must divide it.
  - `--coupled-ocean-books FILE.jsonl`
  - `--mpas-ocean-sea-ice none|mpas-seaice` (X3-a, experimental): with `mpas-seaice`, MPAS-Seaice v8.4.2
    runs under E3SM's cap on the ocean's mesh, coupled each window. It starts from the atmosphere's `xice`,
    with `icedepth` where the atmosphere has one, else 1 m (north) / 0.5 m (south), and `snowh` over the
    ice. The configuration is BL99 thermodynamics with no melt ponds. The atmosphere imports the ice
    fraction into `xice`; its Noah sea ice takes the ice's thickness, snow depth and broadband albedo on the
    coupled cells (`seaice_thickness_opt = 1`, `seaice_snowdepth_opt = 1`, `seaice_albedo_opt = 2` there), and
    over the ice it takes the ice's sensible and latent heat, evaporation, skin temperature (`Si_t`) and
    emissivity from the ice's last export (E3SM's `prep_atm_merge`). The coupled ocean init must keep the iced
    water (`global_init_v842 --keep-sea-ice`). The sea ice's delta-Eddington shortwave needs
    `WOOF_GLIBC239_LIBM64=1`; without it the run is refused by name. The default `none` refuses an iced
    start, as before.
  - `--mpas-ocean-sea-ice-dt S`: the sea ice's step, default the window. It must divide the window.
  - `--mpas-ocean-sea-ice-obs default|prior|osisaf|nsidc` (unset is `default` in the corrected mode and
    `prior` in the exact mode; user decision 2026-12-17): start the coupled sea ice from an observed
    concentration analysis (OSI SAF OSI-401 or NOAA/NSIDC, `woof.ingest.sea_ice_obs`) at the ocean's start
    time. `default` tries OSI SAF, then NSIDC (`DEFAULT_CHAIN`); a start neither covers, or one with no ocean
    cell poleward of 35 degrees, keeps the prior start with a logged note. `osisaf` / `nsidc` names one
    analysis. `prior` (old name `off`) reads none: the atmosphere's `xice`. Where the analysis covers an ocean cell, its fraction is the ice's start and is also written
    to the atmosphere's `xice` there; elsewhere the atmosphere's `xice` stands. The thickness is
    `thickness_ladder`: the atmosphere's `icedepth` where positive, else 1 m (north) / 0.5 m (south). An
    analysis that cannot be read leaves the cells on the atmosphere's ice, with a warning. A restart takes
    the checkpoint's ice and reads no analysis. The start receipt records the analysis (`observed_start`).
    A named analysis needs `--mpas-ocean-sea-ice mpas-seaice`.
- The ocean always sets `config_use_bulk_wind_stress`, `config_use_bulk_thickness_flux`,
  `config_use_activeTracers_surface_bulk_forcing`, `config_sw_absorption_type='jerlov'` and
  `config_calendar_type='gregorian'`. A namelist naming other values for these is refused.
- Also refused by name: a namelist that sets one of those keys to another value (the Registry default
  included); an atmosphere mesh without `areaCell`; coupled ocean cells under atmosphere land (`xland != 2`:
  cull the ocean with the atmosphere's landmask, `python -m woof.hex.mpas_ocean.global_init_v842`); an ocean
  whose init `simulationStartTime` or `config_start_time` differs from the atmosphere run's start.
- `--coupled-ocean-books FILE.jsonl` holds one run's windows: a fresh run empties it, a restart rewrites it
  with the restored windows.
- Refused by name with this mode: `--coupled-ocean-sea-ice` (use `--mpas-ocean-sea-ice`), the other `--coupled-ocean-*` options, and
  the `--mpas-ocean-*` options without the mode.
- `WOOF_GLIBC239_LIBM64=1` (LGPL glibc 2.39 binary64 sin/cos/asin, opt-in, never in wheels): for MPAS-Ocean r8 on a
  sphere it is needed only in exact mode (word-exact parity); exact mode without it is refused by name. Corrected
  mode (default) runs without it, with correctly rounded sin/cos and asin, within rounding of the
  glibc words. No existing default result changes: those runs were refused before. Planar r8 is unchanged.
- `global_init_v842` CLI options: `--cache`, `--bathymetry`, `--analysis`, `--start-time` (default: the
  atmosphere init's xtime), `--name`, `--ssh zero|analysis`, `--velocity rest|analysis`,
  `--vertical-grid` (default `60layerPHC`).
- The Ian case arm: `components/hex/tools/run_coupled_ocean_case.py --mode mpas-ocean --mpas-ocean-init
  --mpas-ocean-namelist [--coupled-ocean-seconds]`.
- Per-window conservation gate (in each window's book): exchange exact; heat and volume within 1e-12 of the
  change or 1e-15 of the content; salt within 1e-12 of the content. With sea ice, the exchange is held
  word for word to E3SM's merge recomputed from the atmosphere's export, the ice's export and the
  fractions. The ice's `Fioi_melth`, `Fioi_meltw` and `Fioi_salt` are part of the ocean's imports.

## Terrain smoothing (`[[domain]] static`)

Preparation automatically adds Rust 1-2-1 passes when a domain exceeds the
measured slope envelope. It checks the final terrain after any high-resolution
overlay, before building the vertical coordinate. Only that domain changes.
Terrain already below the limit keeps its arrays and existing preparation keys.
The limit comes from the local-face clock's combined measured map, capped by
the acoustic stability map, not a location or source-specific threshold.
At 500 m the acoustic cap is 0.85. The clock still checks crest, wind and step.

The static receipt and forecast identity record the domain, additional pass
count, slope before and after, bound, and full terrain hashes. Each changed
domain prints a `terrain: dNN auto-smoothed ...` line. `woof domain` also
surveys an explicitly supplied, locally staged WPS_GEOG terrain tree and writes
`*.terrain-autosmooth.json` when it needs smoothing. Preparation checks the
final overlays again, so a domain survey is not an attestation of a later
high-resolution overlay.

After at most 32 additional passes, terrain still outside the limit is refused
before GPU initialization. Use a coarser grid or smoother terrain input and
prepare again. A previously prepared over-limit forecast is also refused and
names re-preparation as the remedy. A moving domain prepared with
`--statics-corridor` is smoothed once over its whole corridor and starts on
the corridor's crop, so every move shares its edge heights; over steep
ground that footprint can get one more smoothing pass than a fixed domain
would. A moving domain without a corridor that requires smoothing is refused
before initialization: its shared edge heights would differ at relocation.
Use a fixed domain or prepare a statics corridor.

WPS smooths `HGT_M` with whatever its `GEOGRID.TBL` names; the stock table
runs one `smth-desmth_special` pass, and so does WOOF-ArWen unless a domain asks
otherwise:

```toml
[[domain]]
grid_id = 2
# ...
static = { smooth_option = "none" }                       # sampled terrain, unsmoothed
# static = { smooth_option = "1-2-1", smooth_passes = 3 }  # or any GEOGRID.TBL smoother
```

`smooth_option` is `smth-desmth_special` (the default), `smth-desmth`,
`1-2-1` or `none`; `smooth_passes` is a whole number of passes, 1 or more,
default 1. Each domain chooses its own. The default keeps WOOF-ArWen's own
double-precision smoother, within 1.5 mm of WPS on the Alpine domains measured; every
other setting is WPS's single-precision arithmetic, identical bit for bit
to `geogrid.exe` given the same unsmoothed terrain.

`smooth_precision = "wps-float32"` is the option that runs the default
smoother in WPS's single-precision arithmetic as well, so the domain's
terrain is `geogrid.exe`'s bit for bit; `"float64"`, WOOF-ArWen's own smoother,
stays the default. On its own the key keeps the default smoother:

```toml
static = { smooth_precision = "wps-float32" }   # WPS's default, WPS's arithmetic
```

Only the default smoother has the choice. Every other smoother has WPS's
arithmetic alone, so `"float64"` beside one is refused, as is any precision
beside `none`.

Doors: `woof domain --terrain-smoothing none,1-2-1:3` (one item per
domain, the last repeating), and `woof import-namelist`, which reads HGT_M's
setting from `--geogrid-tbl PATH`, else the `opt_geogrid_tbl_path` in
`namelist.wps`, else `./geogrid/GEOGRID.TBL` beside it, and writes it on
every domain as WPS applies one table to all.

The WPS-exact default through the doors: `--terrain-smoothing-precision
wps-float32` on `woof domain` or `woof import-namelist` sets it on every
domain whose smoother is the default. On import, a `GEOGRID.TBL` whose
HGT_M entry carries `smooth_precision = wps-float32` selects it too:

```
name = HGT_M
        ...
        smooth_option = smth-desmth_special; smooth_passes=1
        smooth_precision = wps-float32
```

That key is WOOF-ArWen's, not WPS's: `geogrid.exe` logs it as an unrecognized
option and smooths in single precision as it always does, so one table
serves both. The flag, when given, wins over the table.

With nests:

* A nest's outer rows are still its parent's terrain. As in WRF's
  `blend_terrain`, the first `spec_bdy_width` rows (default 5) take the
  parent's interpolated terrain and the next `blend_width` rows (default 5)
  ramp to the nest's own, so an unsmoothed nest shows its own valleys from
  the 11th row in. Keep the valleys that matter at least that far inside.
* One-way, the parent keeps its own terrain under the nest and each domain's
  setting governs that domain alone. Two-way (`feedback = 1`), the nest's
  terrain, averaged to the parent's cells, and the base pressure and heights
  that go with it replace the parent's under the nest, as in WRF.
* `[experiment] smooth_option` is WRF's `&domains smooth_option`, the
  two-way feedback smoother, and has nothing to do with this key.
* WRF's `smooth_cg_topo` (d01's outer rows blended toward the driving
  model's terrain) is not implemented; `import-namelist` refuses it.
* A moving domain (a `follow` table or `[relocation]`, and every domain
  under it) takes `none`, `1-2-1` up to 3 passes, or a smoother-desmoother
  with 1 pass. More passes carry the smoother past the 3 cells sampled
  beyond the domain edge, the edge rows then depend on where the domain
  sits, and the first move would be refused; the configuration is refused
  at load instead.

Unsmoothed terrain is steeper (a 1 km Alpine domain went from a steepest
slope of 0.85 to 1.07), and the terrain clock (Clock, above) reads it before
the forecast starts. Past the slopes its map was measured on, the clock runs
the configured step and warns that the run may stop: under a 44 m/s crest
wind that domain's smoothed terrain was held to 3.5 s steps, while the
unsmoothed terrain ran 8 s steps (and finished its 3 hours). Watch for that
warning, and set `max_time_step` yourself if the run stops.

Roots built from `WPS_GEOG` on the ERA5, GFS, native HRRR and mapped-source (ICON, ECMWF and the rest) routes carry the setting, and so does every nest.
A root loaded from a prebuilt static cache that does not record its smoothing refuses a non-default setting before integrating default terrain.

## Snow, ice and precipitation-type defaults (changed 2026-12-17)

Each entry gives the before, the after and how to restore the before.

- **Precipitation type (`precipitation_type`, `categorical_*`).** Before: the in-house frozen-share
  heuristic. After: the HRRR-style `hydrometeor` type (UPP `CALWXT_EXPLICIT` from the lowest-level
  hydrometeor fall flux). Restore: `GPUWM_PTYPE_METHOD=heuristic` (other names: `bourgouin`, `ramer`,
  `dominant`). A post-processing product only: model state and every parity pin are unchanged, and exact
  mode takes the same default (no gate compares it with WRF or UPP). Stores imported under the old default
  are not reused.

- **Observed sea-ice start (WRF route).** Before: the forcing's ice fraction, rounded at the land model's
  threshold, over `seaice_initial_thickness` (1 m). After: the OSI SAF (then NSIDC) concentration at the
  start, over a hemisphere thickness prior (1 m north, 0.5 m south). Restore: `WOOF_SEA_ICE_ANALYSIS=off`
  and `WOOF_SEA_ICE_THICKNESS=constant`. The fraction still rounds at the land model's threshold unless
  `fractional_seaice = 1`. Exact mode (`GPUWM_WRF_EXACT=1`, `physics.mode = exact`, or
  `seaice_prognostic = false`) keeps WRF's own start; a missing analysis keeps the forcing's ice with a
  logged note. The coupled-hex flag `--mpas-ocean-sea-ice-obs` follows (default `default`, the same chain).

- **SNODAS on the HRRR-hierarchy and met_em starts.** Before: the forcing's snow. After: the SNODAS
  analysis over CONUS, as every other WRF route does. Restore: `WOOF_SNOW_ANALYSIS=off`.
- **Hex R1 Noah-MP snow start.** `noahmp_snow_tinit = 2` (conduction profile), already the RunConfig
  default there, now pinned. Restore: `WOOF_HEX_NOAHMP_SNOW_TINIT=1`.
- **Prepared-start identity.** `WOOF_SNOW_ANALYSIS`, `WOOF_SNOW_COVER`, `WOOF_SEA_ICE_ANALYSIS`,
  `WOOF_SEA_ICE_THICKNESS`, `WOOF_HEX_SNOW_ANALYSIS`, `WOOF_HEX_SNOW_COVER`, `WOOF_HEX_SEA_ICE_ANALYSIS` and
  `WOOF_HEX_NOAHMP_SNOW_TINIT` are part of a prepared cache's identity; a cache prepared under one setting
  is refused under another. So are `WOOF_SNOW_DA` and `WOOF_HEX_SNOW_DA` (below).

## Snow-depth data assimilation (opt-in, not WRF)

A 2-D optimal interpolation of WIS2 SYNOP snow depth onto the start's snow (`woof/ingest/snow_depth_da.py`;
Brasnett 1999, with ECMWF's parameters from de Rosnay et al. 2014). It is off by default; when off, the start
is byte-identical. WRF/WRFDA has no equivalent, so no oracle gates it.

| Where | Switch | Runs |
|---|---|---|
| WRF route | `WOOF_SNOW_DA=oi` | in `preprocess_land_surface_soil`, after the IMS cover, SNODAS and sea-ice passes |
| Hex | `woof hex init --snow-da oi` or `WOOF_HEX_SNOW_DA=oi` | in the init door, after `--snow-cover` and `--snow-analysis` |
| A cycled WRF leg | `woof run --wrfinput DIR --snow-da oi` | on the state the door reads, before land use and the land state are initialised |
| A cycled run, or a WOOF-RDA surface step | `woof obs snowda apply FILE [--valid T] [--out receipt.json]` | in place on a wrfinput, wrfvar_output, or MPAS init/restart/analysis file |

- **Observations.** SYNOP snow depth is read in place from `bkr/obs/wis2.icechunk` (`land/reports`): per station, the
  report nearest the start within +-3 h. SNOTEL is not assimilated; it stays independent for verification.
- **Background error.** sigma_b is 3 cm and sigma_o is 4 cm. The correlation is SOAR with L = 55 km, times a
  vertical Gaussian with h = 800 m, times a Gaspari-Cohn taper that is zero at 250 km.
- **Quality control.** Gross: depth outside [0, 15] m. Station-model elevation: more than 1500 m apart.
  First guess: more than 5 sqrt(sigma_o^2 + sigma_b^2) + 0.5 max(o, b); the relative term is woof's own, so
  a real pack where the forcing has none is kept. Outside the domain: farther from a land cell than that
  cell's spacing (or 10 km). The file step refuses a layered Noah-MP restart (ISNOW/SNEQV); run it on the
  init.
- **Solve and result.** An exact sparse dual-form OI on the host, deterministic. Depth is kept at or above
  0. Snow water keeps the background density, or 200 kg m-3 where the background is under 1 cm deep. On
  hex, the init's cap and `snowc` rule are applied again.
- **Receipt.** The land receipt (`snow_da`) or the hex init receipt (`observed_snow.snow_da`) records the
  window, each QC count, the increments and the parameter digest. If the store cannot be read, or holds no
  report in the window, the start is left unchanged and the receipt says why.
- **The WRF cycle door.** `--snow-da oi` is off by default; then the run reads nothing extra and its words
  are unchanged. It works with a plain `--wrfinput` run (real.exe or a WRFDA `wrfvar_output`), with
  `--analysis` (on the start or the IAU background) and with `--restart-from WRFRST`. It refuses an input
  holding a layered Noah-MP snow state. `WOOF_SNOW_DA` does not reach this door (it says so). The
  `wrf-import.json` receipt (`snow_da`, per domain) records the window, QC counts, increments and digests,
  and is part of the checkpoint identity. The analysed planes are kept in `OUTDIR/input/snow-da.npz`, so
  `--restart` resumes the same start without reading observations; a `--restart` of a run that was not
  started with `--snow-da oi` refuses it. If no report is found, a warning names why (including a store
  that ends before the start) and the input's snow is kept.
- **Store quality flags.** `WOOF_WIS2_QC=1` (off by default) drops depths the store flags as outside the
  physical or plausible range; the count goes to stderr.
- **Limitation.** The store's snow depth starts 2026-10-06 and runs as far as its last partition (through
  2026-12-21 when checked). Starts outside that range find no observation, and the warning names the
  store's last date.

## Per-cell spacing for cumulus schemes on hex meshes (opt-in, not WRF)

`cumulus_cell_dx = true` (`woof hex forecast --physics cumulus_cell_dx=true`) gives the cumulus schemes that
read one nominal `dx` each cell's own spacing, the one Grell-Freitas and New Tiedtke already read. The default
`false` changes no word. It serves `cu_physics` 1, 5 (with
`ishallow = 1`), 7, 10, 11, 14, 96 (with `nsas_dx_factor = 1`) and 99, and is refused by name with any
other cumulus scheme, with Deng shallow convection, on a lat-lon domain and in exact mode. What it covers:
[mpas-seam.md](../mpas-seam.md).

## Per-cell spacing for column physics on hex meshes (on by default)

`physics_cell_dx` (`woof hex forecast --physics physics_cell_dx=...`) says which column physics reads each
cell's own grid spacing, not the mesh's finest one:

- **unset** (the default): the orographic drag (`gwd_opt` 1 and 3), as in MPAS, in correct and exact mode; in
  correct mode also the subgrid gust of `sf_sfclay_physics` 1, 5, 7 and 91 and the MYNN boundary layer
  (`bl_pbl_physics = 5`), unless `pbl3d_opt = 1`;
- **`false`**: none. Every cell reads the finest spacing, as this path did before 2026-12-23. Use it to
  compare with an older run;
- **`true`**: all of these, in exact mode too. Refused where none is selected and with `pbl3d_opt = 1`.

It acts on graded meshes, in runs on the general column path and in the suites `rrfs_v2_dev`,
`rrfs_v2_tempo_candidate` and `tempo_edmf`; the gust also in the plain `arwen_mpas_column` suite. A run with this key set takes the general column path, so
`false` does not repeat an older run of the plain suite, whose drag read each cell's, and a checkpoint of the plain
suite does not resume with the key. On that path a
uniform mesh gives the same words with every value, and a lat-lon domain has one `dx` and refuses the key. A
checkpoint whose drag read the other spacing is refused by name. One written before the gust and MYNN read each
cell's (`--restart-other-build`, correct mode) goes on with one spacing for them and says so; one that contradicts a named value is refused. The numbers: [FORK.md](FORK.md). What it
covers: [mpas-seam.md](../mpas-seam.md).

## Land-type moisture for slab and Pleim-Xiu on hex meshes

`landuse_mavail` (`woof hex forecast --physics landuse_mavail=...`) says where the slab (`sf_surface_physics = 1`)
and Pleim-Xiu (`7`) land surfaces take their moisture availability from: `true`, LANDUSE.TBL's value for each
cell's land type and season, as on the WRF route (the default); `false`, 1 (a wet surface) in every cell, the rule
before 2026-12-23, in correct mode only. It is refused by name with any other land surface, and `false` in exact
mode. An older checkpoint keeps its 1 with one line, and one that contradicts a named value is refused.
Resume with the same setting the run was started with.

`pxlsm_smois_init = 1`, WRF's default, makes Pleim-Xiu replace the init's soil moisture on the first step by one
computed from the land type. Set `--physics pxlsm_smois_init=0` when the init has soil moisture you trust. The
numbers: [FORK.md](FORK.md).

## Blowing-snow sublimation (opt-in, not WRF)

`blowing_snow = "dery-yau"` (`[run]` or `[[domain]]`; hex: `--physics blowing_snow=dery-yau`) sublimates
drifting snow off a Noah-MP snowpack after each land-surface call (`woof/core/blowing_snow.py`,
`woof/core/kernels/blowing_snow.cu`). The default `"off"` runs nothing and changes no word. It is written
from the papers, not WRF, so no oracle gates it.

- **Rate.** The column sublimation fit of Dery and Yau (2001, BLM 99; the same fit as Dery and Yau 2002,
  JGR 107 D23 4679): a cubic in U10 and the thermodynamic term of Rogers and Yau (1989), mm/day of water,
  clamped at zero. At -10 C, RHi 0.7 and U10 15 m/s it gives 2.86 mm/day.
- **When.** Yes/no, as in Dery and Yau (2002): the column has snow, T2 is below 0 C, RHi is below 1, and
  U10 exceeds the Li and Pomeroy (1997) threshold (9.43 + 0.18 T + 0.0033 T^2 m/s for dry snow, 9.9 m/s
  when the top layer holds liquid). Water and sea-ice cells are skipped.
- **Coupling.** The mass leaves the top snow layer (its ice and thickness, at the layer's ice density),
  or SNEQV and SNOWH when there are no layers. At least 0.1 kg/m2 is left. It enters the air as a surface
  vapour flux before the PBL: `qfx` + Qs, `lh` + Ls Qs and `hfx` - Ls Qs. The total is accumulated in
  `acbssub` (kg/m2).
- **Refused** with any land surface other than Noah-MP (`sf_surface_physics = 4`), and in exact mode
  (`physics.mode = "exact"` or `GPUWM_WRF_EXACT=1`). Runs on the GPU (CUDA and Metal) in one launch.
- **Limitations.** The 2002 paper's saltation normaliser U' has no published value, so the fit is used at
  its reference threshold (6.975 m/s) without the qbsalt(Ut)/qb0 scaling of the 2001 paper. There is no
  horizontal transport (PBSM is not carried). `acbssub` is not written to history or restart files.

## Runtime choices on an existing prepared state

The Python prepared-forecast API accepts `runtime_run_overrides` for run
fields listed in `woof.ingest.prepared_cache.PREPARATION_INERT_RUN_FIELDS`.
Keep the original experiment file, WPS file and preparation digests in
the same preflight keyword bindings. For a prepared RUC configuration:

```python
from pathlib import Path
from woof.prepared_single_domain_forecast import (
    preflight_prepared_forecast, run_prepared_forecast,
)

inputs = preflight_prepared_forecast(
    **original_preflight_bindings,
    runtime_run_overrides={"rdlai2d": True, "usemonalb": True},
)
run_prepared_forecast(inputs, output_directory=Path("forecast-prescribed-surface"))
```

Each value receives the normal run-config validation. The execution plan
records the original and executed values, and the prepared bytes and
their digests remain unchanged. Grid, soil geometry, input sources and
other preparation inputs require a new preparation. The CLI continues
to require the original run-control bytes.

## Not implemented (refused or dropped with a reason)

vertical nest refinement, point-observation FDDA (`obs_nudge_opt`;
grid/spectral and surface analysis nudging are described in [NUDGING.md](NUDGING.md)), implemented active `&stoch` selectors (admitted with a spread warning; see the
`&stoch` row above), unimplemented stochastic field and boundary consumers,
the physics options `docs/public/WRF-OPTIONS.md` lists as refused,
auxiliary input streams (`auxinput*`) and more than one time per history
file (`frames_per_outfile`; WOOF-ArWen writes one), quilt servers, and WRF process/tile
decomposition (`numtiles`, `nproc_x/y` -- dropped; GPU decomposition
is internal). A namelist key outside every table above is a hard
`unmapped key(s)` error: the importer never drops a setting silently.

## Where the values come from

`diff_6th_form = "wrf_461"` keeps the single filter factor and the
three-point specified-boundary exclusion. `diff_6th_factor` is the share of
a two-grid-length wave removed from wind and heat per step. WRF builds the
moisture, number and TKE rows on `dt/3` and so filters them three times
harder. `"wrf_461_whole_step"` (experimental, off by default) filters them as
hard as heat. `"noaa_wrf39"`
uses `diff_6th_factor2` on the full step for moisture and number scalars
and filters to the specified or nested domain edge. Its factor defaults
to 0.04 when unset. `upper_wind_limiter_form` takes the same source names;
the fork form applies its 110 m/s saved-wind limiter in the damping layer
when `damp_opt = 3`. Both source selectors default to `"wrf_461"`.
An imported namelist declaring `diff_6th_factor2` selects both fork forms.

`mp_zero_out` defaults to 0 (off). Mode 1 zeroes non-vapour fields below
`mp_zero_out_thresh` (default 1e-8), and mode 2 also floors vapour at zero.
Either mode floors the outer ring at zero. `mp_zero_out_all = 1` also
applies the pass to number scalars, with the first Registry scalar taking
vapour's rule. Its default is 0. Fork namelists that enable `mp_zero_out`
import with this switch set to 1. No chemistry or tracer array is bound
to this pass. The native member batch declines active fork filter and
upper-wind forms and active zero-out; those configurations use the
ordinary forecast door.

- Schema + invariants: `woof/config.py` (`RunConfig`,
  `validate_run_config`), `woof/experiment.py` (experiment tables).
- Importer: `woof/namelist_import.py`; every decision lands in the
  three-section substitution report.
- Reach-tests: `tests/test_namelist_import.py` (knob-parity battery)
  proves each translated knob lands on the consuming `RunConfig`
  field by driving a distinctive value through the import and
  asserting it reaches the consuming kernel/module -- the tests
  themselves name the per-kernel consumption sites.

## Smoke, dust and air quality (`[shared]`, opt-in)

Off by default: with `chem_sets` absent or empty a run, its wrfout files and
its checkpoints are byte for byte what they were before the option existed.
Turning it on is a few `[shared]` keys. A worked example for the editable
starter (`configs/starters/regional-gfs-rrtmgp.toml`, 12 km with Kain-Fritsch
cumulus) that carries wildfire smoke from NOAA's RAVE fire product plus
GOCART dust, sea salt and black and organic carbon:

```toml
[shared]
chem_sets = "gocart_primary,smoke"
chem_sources = "rave-3km"
dust_opt = 1
seas_opt = 1
wetscav_onoff = -1
```

| key | values | what it does |
|---|---|---|
| `chem_sets` | `smoke`, `gocart_primary`, `dust`, `gocart_lite`, `gocart_simple`, `cams_aq`, comma separated | the transported species; empty is off |
| `chem_sources` | `rave-3km`, `edgar-v81`, `cams-global`, `cams-oxidants`, `wrf-gocart-bg`, `hrrr-native-smoke` | where emissions and start and edge values come from; a smoke run whose `[fetch] source` is HRRR gets `hrrr-native-smoke` (HRRR-Smoke's own smoke as start and edge values) without naming it |
| `fire_emission_mode` | `trailing_24h_dcycle` (default), `observed_hourly`, `daily_mean_dcycle` | how RAVE feeds the fires: by default what each fire gave off in the 24 hours before the start, newest hour included, spread over the day on a diurnal cycle (HRRR-Smoke's method); observed only for hindcasts |
| `dust_opt`, `seas_opt` | 1 GOCART dust (3 AFWA, 4 University of Cologne), 1 GOCART sea salt | dust and sea-salt emission |
| `dmsemis_opt` | 1 GOCART DMS (`gocart_simple`) | ocean DMS emission from seawater DMS: WRF-Chem's own `wrf-gocart-bg` file when `chem_sources` names it, else the Wang et al. (2020) climatology (CC BY 4.0, fetched once and pinned) |
| `dust_schme` | 1 Shao (2001), 2 Shao (2004, WRF's default), 3 Shao (2011) | the University of Cologne scheme's emission model (`dust_opt = 4`); it reads the run's SOILCTOP and its land scheme's air-dry soil moisture, and needs Noah, RUC, Noah-MP, slab, CLM, Pleim-Xiu, SSiB or no land scheme |
| `wetscav_onoff` | -1 (the default when `smoke` is on) | large-scale rain washes species out; 0 turns it off |
| `chem_conv_tr` | 1 (default), 0 | the storms of a run with a cumulus scheme lift the species (WRF-Chem's convective transport); 0 turns it off. On the four WRF package sets under Grell-Devenyi (93) or Grell 3D (with `cu_diag = 1`), where WRF-Chem 4.8.1 itself runs it, the word-exact port of `grelldrvct` acts |
| `conv_tr_wetscav` | 1 (default), 0 | those storms' rain washes out the part of each species that dissolves; 0 only lifts |
| `chem_prep_version` | `"wrf_480"` (default), `"wrf_471"` | which generation of WRF-Chem's `chem_prep` (`chem/module_chem_utilities.F`) fills the air density the chemistry reads. `wrf_480` is WRF v4.8.0 and v4.8.1: `rho` is the dry density `1/alt`. `wrf_471` keeps WRF v4.6.1 and v4.7.1's moist `(1/alt)*(1+qv)`. With `use_theta_m = 1` the temperature comes from the dry theta, `theta_m/(1+Rv/Rd*qv)`, at both values (WRF v4.8.1's form; the older releases' moist-theta temperature is not reproduced). A WRF namelist whose `wrf_reference` predates 4.8 selects `wrf_471`. A flip is refused on restart; older chem headers without the key mean `wrf_471` |

The run then writes `smoke`, `PM2_5_DRY`, `PM10`, `SMOKE_SFC`,
`SMOKE_COLUMN`, `DUST_SFC`, `AOD5502D` and the species rows to every wrfout,
and `woof render --products smoke_near_surface,pm25_near_surface,aod_550`
draws them. Dust needs `woof fetch-geog --datasets chem-dust` once; CAMS
sources need an Atmosphere Data Store key. Every option, refusal and output is
in [SMOKE-AND-AIR-QUALITY.md](SMOKE-AND-AIR-QUALITY.md).

## Space weather (`[shared]`, opt-in)

These keys go beyond WRF and MPAS parity, so each one is off by default. With
each one off, the run executes no new code. The design and the planned layers
(ionosphere, aurora, particle precipitation) are in
[../spacewx.md](../spacewx.md).

| key | default | meaning |
|---|---|---|
| `solar_tsi_opt` | `0` | `1` scales every shortwave output of each radiation call by `TSI(t) / reference`. Shortwave transfer is linear in the top-of-atmosphere flux, so this equals changing WRF's `SOLCON = 1370 * ECCFAC` for every shortwave scheme. |
| `solar_tsi_source` | `""` | The TSI series. A CSV of `YYYY-MM-DD,W m-2` daily means, a NOAA CDR netCDF (`TSI`, `time` in days since 1610-01-01), several paths joined by `:`, or `"nrlssi2"`, which fetches the NOAA NRLSSI2 daily CDR files for the run's years into `~/.woof/spacewx` (or `$WOOF_SPACEWX_CACHE`). Daily means sit at noon UTC and are interpolated linearly. A run time outside the series, or in a gap longer than a day, is refused. |
| `solar_tsi_mode` | `"absolute"` | `"absolute"`: the reference is 1370 W m-2, so the measured TSI replaces WRF's constant. `"relative"`: the reference is 1360.8 W m-2 (the TIM cycle mean), which keeps WRF's calibration and adds only the variability. |
| `solar_ssi_opt` | `0` | `1` moves RRTMG SW's source between its 14 bands with the day's solar spectrum: band b takes `[S_b(t)/TSI(t)] / [S_b/TSI over solar cycle 24]`, renormalised so the total is unchanged (`solar_tsi_opt` sets the total). The 200-263 nm band is about 2.5 % stronger in 2024 than the cycle mean. RRTMG (`ra_sw_physics = 4` with `ra_rrtmg_variant = "rrtmg_legacy"`) and RRTMG-K (`14`) only. With RADM2 chemistry it also scales Fast-TUV's extraterrestrial flux in each of its 17 bins by `[S_i(t)/TSI(t)] / [S_i/TSI over cycle 24]` (not renormalised; see docs/spacewx.md), and with hex's MICM chemistry and `"photolysis": "tuvx"` it scales TUV-x's flux the same way on its 156 bins. |
| `solar_ssi_source` | `""` | The spectral series: `"nrlssi2"` fetches the NOAA CDR daily SSI files (about 13 MB a year) for the run's years into the space-weather cache, or NOAA CDR SSI netCDF paths joined by `:`. Daily means sit at noon UTC and are interpolated linearly; a time outside the series or in a gap is refused. |
| `spacewx_ionosphere_opt` | `0` | `1` adds the climatological ionosphere to every history frame: `IONO_TEC` (vertical TEC, 60-2000 km, TECU), `IONO_FOF2` and `IONO_FOE` (MHz), `IONO_HMF2` (km) and `IONO_NMF2` (m-3), on the domain's columns at the frame's valid time. `2` also applies the storm-time foF2 correction (woof's fit, as `woof spacewx ionosphere --storm`) and adds `IONO_STORM`, the NmF2 ratio R (foF2 is scaled by sqrt(R)); its ap comes from the GFZ index file, the intervals ended by the start, with the latest ap held for every later interval, so `spacewx_f107_source` must be `"gfz"` or a GFZ-format file. It is a diagnostic: the atmosphere integrates identically. |
| `spacewx_f107_source` | `""` | The F10.7 that drives it. `""` or `"gfz"` fetches GFZ's `Kp_ap_Ap_SN_F107_since_1932.txt` into the space-weather cache. A path reads a file in that format, and a number is a fixed flux in sfu. The value at the run's start is held for the whole run (persistence). |
| `spacewx_f107_mode` | `"81day"` | `"81day"`: the mean observed F10.7 of the 81 UT days ending the day before the start. `"daily"`: the day before the start alone. |
| `spacewx_ionosphere_maps` | `"ccir"` | The foF2 maps, `"ccir"` or `"ursi"`. |
| `spacewx_aurora_opt` | `0` | `1` adds the auroral oval (Starkov 1994 on the IGRF-14 dipole) to every history frame: `AURORA_ZONE` (0 equatorward of the diffuse aurora, 1 diffuse aurora, 2 oval, 3 polar cap), `AURORA_DIST` (degrees poleward of the diffuse aurora's equatorward edge, the visibility line), `MAG_LAT` (degrees) and `MAG_LT` (hours), on the domain's columns at the frame's valid time. `2` also adds OVATION Prime 2010's precipitating particle energy flux: `AURORA_EFLUX` (electron energy flux, mW m-2), `AURORA_EMEAN` (electron mean energy, keV) and `AURORA_IFLUX` (ion energy flux, mW m-2), from the solar-wind coupling of the hours that have ended by the start; it needs `spacewx_kp_source = "omni"` or `"swpc"`. `3` also adds `JOULE_POWER` (GW): Knipp et al. 2004's northern-hemisphere Joule power from OMNI2's PC(N) and Dst of the latest hour that has ended by the start and has both (looking back up to 24 h; the receipt names the hour), held for the run, never below 0 and the same in every column (a hemispheric total, not a local rate); it needs `spacewx_kp_source = "omni"`. It is a diagnostic: the atmosphere integrates identically. |
| `spacewx_kp_source` | `""` | The Kp that drives it, held at the run's start (persistence). `""` or `"gfz"`: the observed Kp of the latest 3-hour interval that has ended by the start, in GFZ's index file (fetched; a path reads a file in that format). `"omni"` or `"swpc"`: Kp estimated from the solar wind (NASA SPDF OMNI2 or NOAA SWPC real time) for the latest 3-hour interval whose fitted hours have ended by the start. A number is a fixed Kp in [0, 9]. Either way the Kp must lie within 24 h before the start. |
| `spacewx_epp_opt` | `0` | `1` adds the NO, OH and HO2 that solar protons make in the polar caps (\|dipole magnetic latitude\| >= 60 deg) to the RADM2 rows `no`, `ho` and `ho2`, at each chemistry step, inside `emission.radm2` (booked as emitted): 1.25 NO and one OH plus one HO2 per ion pair, with the ion pairs from the GOES integral proton flux (Bethe stopping in air, 35 eV per pair; `woof spacewx particles` prints the same rates). Only an hour at or above NOAA's S1 threshold (10 pfu above 10 MeV) adds anything. It changes the chemistry; it needs `chem_sets` `radm2` or `radm2sorg`. |
| `spacewx_epp_source` | `""` | The proton flux, held at the run's start (persistence): `"omni"` (NASA SPDF OMNI2, words 43-48), `"swpc"` (NOAA SWPC's GOES feed, the last 3 days) or OMNI2 file path(s) joined by `:`. The hour read is the last one that has ended by the domain's start; one whose >10 MeV flux is missing is refused (OMNI2's proton words are fill from 2021 on: use `"swpc"`). |

`solar_tsi_source` and `solar_tsi_mode` are refused while `solar_tsi_opt = 0`,
since they would do nothing. `solar_tsi_opt = 1` is refused without a
shortwave scheme, and with `swint_opt = 2` (FARMS computes the surface
shortwave every step from its own solar constant). On hex, the generic column
seam and the MPAS-native radiation suite take the same keys (`woof hex forecast
--physics solar_tsi_opt=1 --physics solar_tsi_source=nrlssi2`). The NOAA CDR lags real time by a few months, so a forecast for
the coming days needs a CSV, for example the last measured value carried
forward.

`solar_ssi_source` is refused while `solar_ssi_opt = 0`. `solar_ssi_opt = 1` is
refused with any shortwave other than legacy RRTMG or RRTMG-K (RTE+RRTMGP's
g-point source has its own bands), with `dfi_opt` (the filter's CUDA graph
would freeze the first call's factor), with FARMS (`swint_opt = 2`, whose
surface shortwave would not see the band shares) and on hex's MPAS-native suites (hex's
generic column seam takes it).

The `spacewx_f107_*` and `spacewx_ionosphere_maps` keys are refused while
`spacewx_ionosphere_opt = 0`. `spacewx_ionosphere_opt = 2` is refused with a numeric
`spacewx_f107_source` (it reads ap from the GFZ file). `spacewx_ionosphere_opt = 1` or `2` is refused without a
radiation scheme, since the ionosphere uses the radiation geometry's columns.
It is also refused on a streamed (tiled) domain.
Hex's generic column seam takes it (`--physics spacewx_ionosphere_opt=1`) and
writes each row as one value per cell, `(Time, nCells)`, on one card, on same-host
ranks (`--samehost-devices`) and under full-step local time stepping, with the same
words in each. Hex's MPAS v8.4.2 suite
route also takes the keys from `--physics` and writes the rows per cell, with no
radiation condition (docs/spacewx.md). Its CCIR/URSI maps and IGRF-14 coefficients are
fetched on first use into `~/.woof/spacewx` (or `$WOOF_SPACEWX_CACHE`) and
checked against pinned SHA-256 sums. The GFZ index file is a living record, so
it has no pinned sum: it is fetched again when it ends before the day before the
start (and once more when that day's flux is not yet released), its format is
checked on reading, and its SHA-256 is printed with the rest of the
ionosphere's receipt as the run starts (the `[spacewx ionosphere]` line).

`spacewx_kp_source` is refused while `spacewx_aurora_opt = 0`;
`spacewx_aurora_opt = 2` is refused unless `spacewx_kp_source` is `"omni"` or `"swpc"`,
`spacewx_aurora_opt = 3` unless it is `"omni"`, and
`spacewx_aurora_opt = 1`, `2` or `3` is refused without a radiation scheme, on a streamed
domain, for the same reasons as the ionosphere rows (hex's generic column seam
and hex's MPAS v8.4.2 suite route write them per cell from `--physics`). For the aurora
the GFZ file is fetched again when it lacks the latest 3-hour interval that has
ended by the start, since the latest Kp is the one that matters (the cached file
is kept if GFZ cannot be reached). A fetched Kp is held per source and start in
the space-weather cache, so resumes and nests use the same value. The Kp, the interval it belongs to and the
source are printed as the run starts (the `[spacewx aurora]` line), and with
`2` also OVATION's dPhi/dt, the coefficients' SHA-256 and the hemispheric power,
and with `3` the PC(N), Dst, their hour and the Joule power.
The OVATION Prime coefficients (NOAA's public-domain ovation-prime 2.3.0 zip,
24 MB) are fetched on first use into the space-weather cache and checked
against a pinned SHA-256. Both aurora
keys are output-only, so a restart may switch the rows on or off.

`spacewx_epp_source` is refused while `spacewx_epp_opt = 0`. `spacewx_epp_opt =
1` is refused without RADM2 chemistry (the `emission.radm2` rows `no`, `ho`
and `ho2`), with no radiation scheme (the polar caps are placed on the
radiation geometry's xlat/xlong) and on a streamed domain. Hex takes both keys
in the `--chemistry-config` `wrf_chem` block (either hex route; the caps come
from the cell centres, so no radiation check applies) and refuses them as
`--physics` overrides. Each domain
holds the hour before its own start, kept per source and start in the
space-weather cache (`epp-flux`), so a resume holds the same hour and a nest
started with its parent holds its parent's. The hour, the source's SHA-256 and whether it is an event are
printed as the run starts (the `[spacewx epp]` line). Both keys change the
forecast, so they are part of the restart identity.

## What a WRF namelist setting becomes

[Which WRF namelist values import](WRF-NAMELIST-VALUES.md) lists every setting with a
closed set of values, the values that import and why the rest are refused. It is
written from the importer's own tables.

One rule: a namelist setting that changes the forecast either maps onto an
implemented equivalent or is **refused with the breakage named**; it never
imports to run as something else. `tools/namelist_door_audit.py` checks
every WRF v4.7.1 key against it (each key written off its Registry default
into a valid pair, one at a time), and `tests/test_namelist_door_audit.py`
keeps the count of keys consumed with no record at zero.

| Namelist asks for | What the importer does |
|---|---|
| `mp_physics = 55` (Jensen-ISHMAEL) | imports as 55 and runs the scheme |
| `mp_tend_radar = 1` (operational fork radar latent heating) | applied on `woof run --wrfinput` when the WRF input carries the cloud analysis's `RAD_TTEN_DFI_1..4` and `TTEN_TIMES`, as the operational fork applies them (the tendency replaces the clamped microphysics heating where the radar covers, the last slot holding after its time); refused, with the breakage named, on a door whose input has no tendency (GRIB, met_em). WOOF-ArWen's radar heating from observed reflectivity is the `[radar_heating]` table |
| `ra_sw_eclipse = 1` | exact when WRF's eclipse table has no eclipse inside the run; refused, with the eclipse named, when it has one |
| `&dynamics top_lid` omitted | WRF's open top (`top_lid = false`); write `.true.` for a sealed lid |
| `&chem` with `chem_opt` on | mapped onto WOOF-ArWen's chemistry (`chem_sets`, `chem_sources`, the carried `&chem` keys) or refused key by key; never run with no chemistry |
| a `&stoch` selector with no consumer | refused, naming the WRF operation that would be lost |
| `fractional_seaice = 1` with Noah (2) or Noah-MP (4) | WRF 4.7.1 ice/open-water surface calls and post-land blend; named opt-in with measured extra native work. Noah surface plus land: 1.526x; Noah-MP surface layer: 1.958x, shared-card measurements. See [surface options](PHYSICS.md#wrf-471-noah-and-sea-ice-options). |
| `hailcast_opt = 1` | GPU WRF HAILCAST and PSD hail diameter; automatic at spacing up to 4 km by default. `haildt` is seconds (60 by default, 0 means every step); `hailcast_version` picks operational HRRR v4's stone model (`wrf_39_noaa`, default), WRF v4.6.1's (`wrf_461`) or WRF v4.8.1's (`wrf_481`); [hail diameter products](HAIL-DIAMETER.md) |
| `dfi_opt = 1..3` | WRF's DFL (1), DDFI (2) and TDFI (3). 2 and 3 begin with a backward integration, which moves water vapour with `moist_adv_dfi_opt = 0` (WRF's default) or `1` (positive-definite, its upwind dissipation signed by the time step as in WRF); 2 (monotonic, which this port's moisture transport does not run) is refused with them by name. GPU digital filter initialization with native startup passes and Rust coefficient/output paths; filters 0..7 retain native arithmetic. Filter 8 is opt-in: "native WRF 4.7.1 fails here; this fixes it, not bitwise to WRF". See [DFI startup](PHYSICS.md#digital-filter-initialization) for supported controls and limits. |

The unmodified operational 3 km namelist (NOAA-EMC/HRRR v4.1.21
`parm/conus/hrrr_wrf.nl`) is refused with its four uncarried smoke
settings listed in one message (smoke dry deposition, `enh_vermix`,
`flam_part`, smoke direct radiative feedback); with those changed it
imports with `chem_sets = "smoke"` and HAILCAST enabled.
Its WPS partner (`parm/conus/hrrr_namelist.wps`) names
`geog_data_res = 'modis_15s+modis_fpar+modis_lai+30s'`, which builds: the
15 arc-second MODIS land use, the MODIS FPAR greenness fraction (the same
dataset and interpolation as `default`), the 30 arc-second MODIS LAI and
the 30 arc-second soil types, as WPS 4.6 `GEOGRID.TBL.ARW` selects them.
The 15 arc-second land use has no lake class, so geogrid writes
`NUM_LAND_CAT = 20` for it and WRF's real.exe stops on the pair's
`num_land_cat = 21`; the importer refuses that value by name with the same
reason (set `num_land_cat = 20`). Stage the two datasets the default fetch
does not carry with
`woof fetch-geog --datasets modis_landuse_20class_15s,lai_modis_30s`.


## GFS humidity, snow and model-top preparation

GFS RH is converted with WPS `fix_gfs_rh` before horizontal interpolation,
including the 2 m field. Below freezing this uses the existing mixed-phase
saturation conversion; ERA5 and explicitly water-relative routes retain their
own conventions. Lakes use the water mask for ice and skin temperature and
exclude land snow.

A lake GFS does not resolve takes the 2 m air temperature there, averaged over
the first day of the forcing (or as much of it as is posted), as on every other
route. This is the default, `gfs_lake_skin = "air_temperature"`.
`gfs_lake_skin = "wps"` in the experiment's `[ingest]` table (a complete
`[case_data]` table also accepts it) gives such a lake the skin temperature of
the nearest GFS water however far away it is, as WPS metgrid and real.exe do,
and is the default under strict numerics and under
`water_temperature_policy = "wrf_compat"`. Other inland water (enclosed water
that is not a land-use lake) keeps the inland-water reach either way, and the
preparation log counts the cells it fills.

On every route, open water starts no colder than it freezes: 273.15 K for a lake,
271.35 K for the sea. Where a source's land-sea mask is a fraction (ECMWF, ICON,
Canada's models), a source cell that is water with some land in it holds one
temperature for both, so the water of the model takes the nearest source cell
that is all water, up to three source cells away, and without one the cell's own
temperature less its land's share. Neither rule acts under strict numerics or
`wrf_compat`.

The 2 m temperature, dew point, relative humidity and mixing ratio over
inland water use the same reach. A reservoir with no source water within it
keeps the source's own 2 m air over that place, as WPS metgrid interpolates
it, instead of the air over the nearest source water, which can be another
basin hundreds of kilometres away; the preparation log counts these cells.
The native HRRR route does the same for its 2 m temperature and mixing ratio.

A source gives no ice for a lake it does not resolve, so a start takes its
lake ice from an observed snow and ice analysis: the NOAA/NESDIS IMS daily
Northern Hemisphere analysis (NSIDC data set G02156, 1 km, with 4 km as the
fallback), valid at 00 UTC on the start day or up to three days earlier. A
lake cell is frozen where the analysis shows lake ice, or, for a lake too small
for its water mask, snow-covered ground. The cell then starts with
`SEAICE = XICE = 1` and a skin temperature of at most 271.4 K, and the soil
column is built as for sea ice. Open cells keep the rule above, and ice the
forcing already has is never removed. Every domain of a nested tree is frozen
from the same analysis on its own grid. This is the default,
`lake_ice = "observed"`, for every source without lake ice of its own. HRRR and
RRFS run a lake model and keep its ice, but they hold some small lakes below
freezing without any. So on a start from either, a lake cell without ice is
decided by the same analysis where its skin is below 273.15 K and that skin or
the 2 m air is colder than 271.4 K. Every other lake cell keeps the source's
word, frozen or open. A domain
without such a cell downloads nothing. When no analysis can be read, one line in
the log says so: a cell starts frozen where the source's own water is colder than
271.4 K, and open where it is not or where the source has no water within reach.
`lake_ice = "observed"` in the config asks the analysis for every lake cell.
An ERA5 file that holds ERA5's lake ice keeps it. The analysis covers the Northern Hemisphere from 2 December
2014; an earlier start, and one with no lake north of the equator, keeps the
source's ice. Under strict numerics and under
`water_temperature_policy = "wrf_compat"` only a GFS start reads the analysis,
unless `lake_ice` is written in the config. The preparation log says which analysis it read
and how many cells it froze, and the source identity records the file and its
SHA-256. The analysis is fetched without a key into
`~/.woof/cache/surface-obs` (`WOOF_SURFACE_OBS_CACHE` moves it). On a machine
without network access, put the file there under its own name. When no
analysis can be read, the run prints a warning that names each file it tried,
and keeps the forcing's ice for that run only. The analysis is asked for only
when a domain of the tree has land-use lake cells; a domain without any says so
in one line and nothing is downloaded. `[ingest] lake_ice = "wps"` (or
`woof go --lake-ice wps`, which writes that key into the run's copy of the
config) keeps the forcing's ice outright, which is what WPS and real.exe give,
and fetches nothing. `woof domain` writes `[ingest] lake_ice = "observed"`
into every GFS config it emits, and `woof go --dry-run` names the choice. The
key's older name, `gfs_lake_ice`, is still read in `[ingest]` and in a complete
`[case_data]` table; two different values are refused.

The snow water of a GFS start is WPS's, `SNOW = 2 * WEASD`, and its depth is
GFS's own SNOD. With `[ingest] snow_depth = "wrf"` the depth is WPS's too,
`SNOWH = 0.005 * SNOW`. To retain the raw GFS WEASD beside SNOD,
add `gfs_snow_convention = "raw"` to the experiment's `[ingest]` table (a
complete `[case_data]` table also accepts it). The decoder
records the convention and refuses a cached decoder result using another
convention. Direct bridge callers can select the same behavior with
`GPUWM_GFS_SNOW_CONVENTION` (`wps`, the default, `wps-source-depth` or `raw`); normal preparation uses the experiment policy.
The key also governs every other source whose snow water is this field, read or borrowed: GDAS, GEFS and its reforecast,
AIFS, AIGFS, AIGEFS, HAFS, older IFS cycles and Earth-2 starts on GFS land. There `SNOW = 2 * WEASD` too, and a SNOD the
file gives is kept ([SOURCES.md](SOURCES.md), "Snow and sea ice at the start").
This default establishes WPS parity. On one winter start (2025-02-20 12Z,
71,467 snow-covered US land cells around the Great Lakes) it was also closer
to the SNODAS snow analysis than the raw value: snow water bias +3.5 mm
(RMSE 23.2 mm) against -17.8 mm (35.7 mm) for raw WEASD. That is one case.

Fetched and decoded pressure ladders include at least one level strictly above
`p_top`. A 100 hPa top therefore includes 70 hPa. An old full-file download can
be decoded again; an old subset missing that extra level must be fetched again.

## Two-way feedback and a moving nest's precipitation

With `feedback = 1` the parent's accumulated precipitation (RAINNC, RAINC, RAINSH) inside the nest's feedback window
is the nest's mean over each parent cell, WRF's Registry "avg" rule. When the nest moves (`[relocation]` or a follow
table), the first feedback after the move replaces the parent's own totals on the cells newly inside the window with
the nest's, as WRF's own moving nests do (WRF 4.6.1 `frame/module_integrate.F`, `integrate`: `med_nest_feedback`, then
`med_nest_move`; RAINNC is Registry `rh01du`, averaged by `copy_fcn` in `share/interp_fcn.F`), so the d01 counters in
the history files can fall there once per move by the parent-minus-nest difference. Under heavy rain this is large
enough to see: on a 3 km parent with a 1 km nest moving through the 16 May 2024 East Texas convective system (HRRR 23Z
start), each of five moves 15 minutes apart lowered 463 to 749 parent cells, by up to 38.2 mm at one cell, with 184 to
700 cells lowered by 0.01 in or more; on a nearly dry case it was 7 cells and 5.6e-5 mm. The files keep WRF's values.
The engine records each move's replacement (cells and millimetres) on every later d01 frame, in the global attributes
`GPUWM_RAIN_RELOCATION_CARRY` (a JSON head) and `GPUWM_RAIN_RELOCATION_CARRY_0001`, `_0002`, ... (the cells, 3,000 to
an attribute), and in an ensemble's `rain_relocations` receipt. The run-total and windowed precipitation maps
(`qpf_total`, `qpf_1h`; an ensemble's rain total and 1, 3 and 6 h QPF) add it back, so a total or window across a move
is the rain that fell, never negative and never a hole. Where the nest had more than the parent, the replacement
raised the counters, and that rise is taken out of the window too. On the case above, the run total at hour 2 differs
from the files' counters on 3,737 cells, by up to 1.69 in. The ensemble door lets a member's d01 total fall only on
those cells, at that move, by at most the recorded amount; any other fall is refused as a counter reset. Point and
column readouts read the files' counters as written.
