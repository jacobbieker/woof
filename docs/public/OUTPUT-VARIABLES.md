# Choosing which variables the wrfout files carry

A forecast writes its whole history inventory every output period. On a
nested tree at forecast cadence that is what fills a disk: the 1 km child
writes an order of magnitude more bytes than its 12 km parent at the same
cadence, and most of them are three-dimensional volumes nobody on that run
is going to open.

WRF's answer is `iofields_filename`. WOOF-ArWen's is the `[output]` table, and
it is a **selection over the inventory the run already produces** rather
than a second inventory of its own.

```toml
[output]
history_drop = ["QNRAIN", "QNSNOW", "QNGRAUPEL"]
```

That is the whole configuration. Everything else the run produces still
lands in the file, in the same order, with the same header.

## From a WRF namelist

`woof import-namelist`, `woof run --met-em` and `woof run --wrfinput` read
the file `iofields_filename` names, beside the namelist:

| in the WRF namelist and its field file | in WOOF-ArWen |
|---|---|
| `-:h:0:QSNOW,QGRAUP` | `output = { history_drop = ["QSNOW", "QGRAUP"] }` on the domain |
| `+:h:7:T2,U10,V10` with `auxhist7_interval` shorter than the history interval and dividing it | `quicklook = { every_s = ..., history_vars = ["T2", "U10", "V10"] }`: these variables between the full frames, in `quicklook/wrfout_dNN_<time>` |
| the same with an interval of whole history intervals | nothing to add: the wrfout files hold those variables at those times |
| an interval that neither divides the history interval nor is a whole number of them, such as 40 minutes on hourly history | the same quick-look stream at the largest step that reaches both, here every 20 minutes: every time asked for is written, and the ones between as well (a warning says so). A step under five minutes, or over six frames written for each one asked for, is not taken: the stream's fields are then in the wrfout files at the history times |
| two or more such streams | one quick-look stream with all their variables, at the largest step that reaches every one of their times |
| `auxhist7_begin` / `auxhist7_end` (minutes, or the `_d`, `_h`, `_m`, `_s` forms) on such a stream | `begin_s` / `end_s` in the same `quicklook` table: quick-look frames only from the begin to the end, both included, in seconds from the domain's start; the full frames are not touched. Two or more streams share the span from the earliest begin to the latest end. A begin that is not a whole number of the stream's intervals starts at the first quick-look time after it (a warning says so) |
| `frames_per_outfile` above 1 | one file per time; `ncrcat wrfout_d01_* wrfout_d01_all.nc` joins them |

Anything asked for that will not be written, a variable WOOF-ArWen has not or a
stream whose interval does not fit, is a `WARNING` line at the end of the
import and before the run starts.

## What the default writes

`[output]` absent writes everything the run produces except eleven 3-D
fields a physics scheme carries for itself, which WRF also keeps out of its
history files: `EXCH_H`, `EXCH_M`, `TSQ`, `QSQ`, `COV`, `SH3D`, `SM3D`,
`QI_BL` from the boundary-layer scheme and the heating rates
`RTHRATEN`, `RTHRATLW` and `RTHRATSW`. They were 31 percent of a file's raw
data and 43 percent of its size on disk, and no map, sounding or export
reads them. `QC_BL` stays: the simulated infrared map draws the boundary-layer
scheme's own cloud from it and `CLDFRA_BL`. Checkpoints still carry them all.

Where a radiation scheme produces them, the [surface solar
fields](#surface-solar-fields) are written too.

`preset = "full"` writes them too: the whole inventory, in the same order.
A strict WRF process (`GPUWM_WRF_EXACT=1`) writes the full
inventory unless its `[output]` table names a preset.

## Three ways to say it

### A named preset

```toml
[output]
preset = "minimal"
```

| preset | what the tape carries |
|---|---|
| `"standard"` | **the default.** Every variable the run produces except the eleven scheme internals above. |
| `"full"` | Every variable the run produces. |
| `"minimal"` | the 2-D surface state and the accumulators: `T2`, `Q2`, `TH2`, `PSFC`, `U10`/`V10`, `TSK`, the surface energy budget (`HFX`, `LH`, `QFX`, `GRDFLX`, `SWDOWN`, `GLW`, `OLR`), `PBLH`, the precipitation and snow accumulators, `UP_HELI_MAX` and the interval wind extremes (`WSPD10MAX`, `U10MAX`/`V10MAX`, `GUST`, `W_UP_MAX`/`W_DN_MAX`, produced under `nwp_diagnostics = 1`), the grid metadata and the land identity, plus the two structural volumes below. |
| `"severe"` | `minimal` plus the storm-scale volumes: `U`, `V`, `W`, `PH`, `P`, `PB`, the hydrometeor mixing ratios and number concentrations, `REFL_10CM`, and the per-level interval-mean winds when `level_wind_mean` is on (see [Per-level interval-mean wind fields](#per-level-interval-mean-wind-fields)). It sheds the restart-only scheme carriers no render product reads. |
| `"energy"` | what a forecast along power lines, substations and renewable sites is sampled from (`woof energy extract`): the column winds and theta (`U`, `V`, `W`, `T`), the height and pressure coordinate (`PH`, `PHB`, `HGT`, `P`, `PB`), `QVAPOR`, `QCLOUD`, `QRAIN`, `QICE`, `QSNOW`, `QGRAUP`, the near-surface state (`T2`, `Q2`, `U10`, `V10`, `PSFC`), the surface shortwave trio (`SWDOWN`, `SWDDNI`, `SWDDIF`, `COSZEN`), `RAINNC`, `RAINC`, `SINALPHA`/`COSALPHA`, the georeference, and the history-interval wind extremes `WSPD10MAX`, `U10MAX`/`V10MAX`, `GUST`, `W_UP_MAX`/`W_DN_MAX` when the run sets `nwp_diagnostics = 1` (see [Wind maxima and gusts](#wind-maxima-and-gusts)), and the per-level interval-mean winds when `level_wind_mean` is on (see [Per-level interval-mean wind fields](#per-level-interval-mean-wind-fields)). |
| `"windfarm"` | **only 2-D planes**, for a wind-farm reanalysis whose reader is `woof energy extract`: the hub-height wind and its interval statistics plus the hub-height scalars (`T_HUB`, `P_HUB`, `RHO_HUB`, `QV_HUB`, `QC_HUB`, `QR_HUB`, `QNC_HUB`; see [Hub-height wind fields](#hub-height-wind-fields)), the near-surface state (`U10`, `V10`, `T2`, `Q2`, `PSFC`, `TSK`), the boundary layer and surface fluxes (`PBLH`, `UST`, `HFX`, `LH`, `SWDOWN`), `RAINNC`, `RAINC`, `SNOWNC`, the interval wind extremes (`WSPD10MAX`, `U10MAX`/`V10MAX`, `GUST`, `W_UP_MAX`/`W_DN_MAX`), the per-turbine power rows when `windfarm_turbines` is set (see [Wind-farm power fields](#wind-farm-power-fields)), the in-model scheme's `POWER` and (`mav`, native `fitch`) its `TURBINE_POWER`/`FARM_POWER`, `SINALPHA`/`COSALPHA`, `LANDMASK` and the georeference. **No 3-D volume**: it is the one preset that does not carry the structural `T` and `PHB` (see [What cannot be dropped](#what-cannot-be-dropped)). It needs `hub_wind = true` or `hub_heights_m`, and is refused without them. The reason for every field is the table `woof.io.history_selection.WINDFARM_FIELD_REASONS`. |
| `"balloon"` | what a high-altitude balloon trajectory is sampled from, at a short cadence on a deep column: the column winds (`U`, `V`, `W`) with `SINALPHA`/`COSALPHA` to rotate them earth-relative, theta, pressure and geopotential (`T`, `P`, `PB`, `PH`, `PHB`), `QVAPOR`, `QCLOUD`, `QICE`, `QRAIN`, ONE subgrid turbulence volume per domain (`TKE` on a `km_opt = 2` large-eddy domain, `QKE` on a MYNN domain), the near-surface state and fluxes (`PSFC`, `T2`, `Q2`, `U10`, `V10`, `HFX`, `LH`, `UST`, `SWDOWN`, `GLW`), `RAINNC` and the georeference. Thirteen volumes: about 52 bytes per cell per frame (52.4 priced by the disk planner on a 256-level domain, staggering and 2-D planes included). Its render-product count has not been measured. |

A preset is a filter over what the run produced, so a member the run
does not produce is simply absent from the tape, never zero-filled:
`severe` on a warm-rain scheme has no `QICE`, and `energy` has no
`SWDDNI`/`SWDDIF` unless the run writes a direct/diffuse split (see [Surface solar fields](#surface-solar-fields)).

### What each preset buys, measured

Against one real 1 km frame of the proof run (49 levels, WSM6, RRTMG),
asking the real renderer how many of its catalog it can draw:

| tape | variables | `rw_wrfbatch` | products renderable |
|---|---|---|---|
| minimal, with no 3-D at all | 57 | **refuses the file** | - |
| minimal (`T` structural) | 58 | opens | 30 |
| + `P`, `PB` | 60 | opens | 38 |
| + `PH` | 61 | opens | 42 |
| + `QVAPOR` | 62 | opens | 66 |
| + `U`, `V`, `W` (≈ `severe`) | 65 | opens | 160 |
| the full inventory | 74 | opens | 162 |

`energy` was measured separately, on one 3 km frame of a 2-hour
HRRR-forced run (49 levels, Thompson, RTE+RRTMGP) with a newer renderer
whose catalog is larger, so its figure is its own pair and not a rung of
the ladder above: the full tape (82 variables) renders 207 products and
the same frame trimmed to `energy` (37 variables) renders 174. It keeps
every volume the ladder's large rungs need and sheds `REFL_10CM` (radar
products fall back to a generic hydrometeor dBZ), `MU`,
`UP_HELI_MAX`, `OLR` and the land-surface rows.

The first row is why `T` is structural: a tape with no `T` is not a
smaller wrfout, it is a file the estate's own reader will not open.

### An explicit keep list

```toml
[output]
history_vars = ["T2", "U10", "V10", "RAINNC", "REFL_10CM"]
```

The structural fields ride along automatically, so the list stays about
the science you want. See [What cannot be
dropped](#what-cannot-be-dropped).

### An explicit drop list

```toml
[output]
history_drop = ["QICE", "QSNOW", "QGRAUP"]
```

`history_vars` and `history_drop` are an include list and an exclude list
over the same inventory, and there is no rule for which would win, so
setting both is refused. `preset` and `history_vars` are two spellings of
the same include list and are likewise refused together. A preset **may**
be trimmed further with `history_drop`:

```toml
[output]
preset = "severe"
history_drop = ["QHAIL"]
```

## Per domain: keep the parent whole, trim the child

The same table sits inline on a `[[domain]]`, exactly as `[tiles]` does,
and it overrides the tree-wide one for that domain:

```toml
[output]
preset = "severe"           # the tree-wide default

[[domain]]
grid_id = 1
# ... no output table: this domain takes the tree-wide "severe"

[[domain]]
grid_id = 2
# ... the 1 km child, which writes the bytes
output = { preset = "minimal" }
```

A domain that speaks overrides the tree-wide table **entirely** rather
than merging key by key: "the preset from the tree, the drop list from
the domain" is a configuration nobody can read off the file.

## What cannot be dropped

Some fields are not merely important, they are what makes the file
readable at all: the horizontal georeference (`XLAT`, `XLONG`), the
terrain and the mass/vertical coordinate the eta levels are defined
against (`HGT`, `ZNU`, `ZNW`, `P_TOP`, `MUB`, `PHB`), the time
coordinate WRF tooling reads (`Times`, `XTIME`, `ITIMESTEP`), and the
perturbation potential temperature `T`. A wrfout missing one of those is
not a smaller wrfout; it is a file no reader in the estate can place a
value in. Naming one in `history_drop` is refused, and the refusal says
which set it belongs to and what to drop instead.

`T` is in that set for a measured reason rather than a stylistic one: a
tape written without it is rejected outright by `rw_wrfbatch`, *"Open
WRF ... failed and the file is not a supported post-processed WRF
archive"*: the whole file, not one product. It costs one 3-D volume;
see the table above.

The `windfarm` preset is the one exception, and it is deliberate: its
reader is `woof energy extract`, which reads the hub-height planes, not
a WRF post-processor, and the two structural volumes `T` and `PHB` would
be 99 planes on a 49-level leaf, as many as every plane the preset keeps
at six hub heights. A `windfarm` tape therefore does not open in
`rw_wrfbatch`, and the plan-time warning says so (0 render products).
Every other structural field stays forced.

`REFL_10CM` is deliberately **not** in that set. It is a large volume and
dropping it is a legitimate thing to want: you just lose the
reflectivity products, which is what the next section is about.

## What it costs you in pictures, said before the run

WOOF-ArWen owns the render product catalog, so it can answer "which plots does
this selection cost me?" at **config resolution** rather than three hours
later in an empty render directory. One warning per domain, naming the
product and the variable:

```
warning: d02 of case.toml: [output] preset=minimal drops 132 variables,
  so these render products can no longer be drawn from this run's
  history: composite_reflectivity needs REFL_10CM; refl needs REFL_10CM.
  Keep the variable(s) if you want the product(s); otherwise this is the
  storage you asked for.
```

A short drop list is spelled out; a preset sheds more names than anyone
reads, so it is counted instead and the product-to-variable mapping --
the half you can act on -- stays in view.

It is a warning and not a refusal. Shedding a product deliberately is
exactly what the table is for.

## And again at the render front door

A trimmed run stamps what it did into every file it writes:

```
GPUWM_HISTORY_PRESET    = "full"
GPUWM_HISTORY_SELECTION = "preset=full history_drop=QCLOUD,QRAIN,REFL_10CM"
GPUWM_HISTORY_DROPPED   = "QCLOUD,QRAIN,REFL_10CM"
```

so `woof render` can name the cause instead of reporting an absence.
Asking for a product whose input this run dropped is refused at the front
door, before a run directory is claimed:

```
woof render: every product you asked for needs a variable this run did
not write.
  composite_reflectivity is drawn from REFL_10CM, which this run's
  [output] history_drop / preset did not write.
  remedy: re-run without dropping the variable(s) -- delete the name from
  [output] history_drop, or widen the preset (severe keeps the
  storm-scale volumes, full keeps everything).
  # to see what THIS file can still draw:
  #   woof render --list-products FILE
```

Ask for a mix and the survivors are still drawn; the casualties are named
in a `note:` line rather than quietly missing from the directory.
`--products all` is unaffected: it asks for whatever the file supports.

A full-default run stamps none of those attributes, so its header is
unchanged and nothing downstream can tell this feature exists.

## Checkpoints are a different stream

`restart_interval_s` writes `gpuwmrst_*.npz` **checkpoint** files from
model state; `[output]` selects what the **history** tape carries. They
are different files written by different code, and the selection is
deliberately kept out of the restart identity, so a run that filled its
disk can resume with a trimmed tape, and a trimmed run resumes a full
run's checkpoints. Nothing about the forecast changes: same trajectory,
same numbers, same fingerprint.

## How a history frame leaves the model

A history frame is written in the background. What the model waits for
depends on where the domain's numbers live. None of it changes a byte of
any file: every path below writes the same arrays, in the same order, through
the same writer.

**A resident domain** (no `[tiles]`). The frame's selected fields are
copied on the device, on the model's own stream, into buffers the writer
keeps. A side stream then copies those buffers to page-locked host memory,
and a writer thread writes the file. The model waits only for the device
copy. It used to wait for the whole copy over PCIe to the host. Before the
next frame reuses the buffers, the model waits for the previous host copy to
finish, which normally finished long before.

The buffers are extra device memory: one copy of the frame's selected
fields, held for the run. They are used only when the run's priced memory
plan (the resident admission `woof run`, `woof go` and the prepared runners
take before they build the domain) leaves that much room on the card. The
writers on a card share that room, and each writer is capped at 4 GiB.
Otherwise the frame is copied the old way, and the receipt says why:

| reason | when |
|---|---|
| `unpriced` | nothing priced this card (a harness, an unread card) |
| `outside-priced-plan` | the buffers do not fit what the plan leaves |
| `over-cap` | the frame is larger than 4 GiB |
| `device-allocation-failed` | the card refused the allocation |
| `disabled` | `WOOF_ASYNC_HISTORY=off` |

**A `[tiles]` host-store domain.** The frame is copied out of the host
store with one memcpy, then handed to the writer thread. The model goes on
sweeping. It used to wait between two sweeps for the whole netCDF write: a
5.24 GB frame took 81 s. The next frame of that domain waits for this one's
write to finish, because it refills the same copy. The copy is held only if
it fits host RAM beside the run. The reserve is the asynchronous
checkpoint's: the larger of 2 GiB and 5% of RAM. Otherwise the frame is
written from the store and drained before the next sweep, as before, with
the reason `insufficient-host-ram`.

**Queue depth.** Each domain's writer can hold `[output]
history_queue_depth` frames queued behind the one it is writing. The
default is 1. Each queued frame is one page-locked host copy, and a depth
whose copies would not fit host RAM is lowered.

**Locking.** The Rust writer (the default engine) takes the process-wide
netCDF lock only for the netCDF4 read-back that validates a finished tape.
Nested domains' tapes are therefore written at the same time. The netCDF4
engine (`WOOF_WRFOUT_WRITER=python`) still holds the lock for its whole
session.

**Output identity.** The Rust writer computes each tape's SHA-256 while it
writes the bytes, in file order. It is the same digest a re-read gives, and
the run's frame records carry it. The writer no longer reads every finished
file back to hash it. It still checks that the file it renames is the file
it hashed: same file, same length, and the address names it.
`WOOF_OUTPUT_IDENTITY_VERIFY=1` also re-reads every tape and refuses one
whose read-back digest differs. A tape written out of file order, a library
built before this change, and the netCDF4 engine all fall back to the
re-read, and the receipt names why.

**Hex.** `woof hex forecast` captures each frame and runs its physical
gate on the model thread, as before, so a refusal lands on the same step.
The netCDF write, its zlib compression, the stamps and the file hash then
run on a background thread. `WOOF_ASYNC_HISTORY=off` writes them inline
again.

The run receipt's `history_writes` block records, per domain:

* the copy mode and its reason;
* the requested and effective queue depth;
* the engine, and what the netCDF lock covers;
* the identity mode counts;
* each frame's model-loop cost: host seconds inside the submit, and
  producer-stream seconds between CUDA events around it;
* the `[tiles]` frame mode.

`WOOF_ASYNC_HISTORY` (`auto`, the default; `off`; `on`) switches all of it
off. `on` also allows the device buffers when no plan was priced, using
the card's live free memory; it is meant for benchmarks.

## Demo

A two-domain forecast that keeps the storm volumes on the 3 km parent and
writes surface-only on the 1 km child:

```toml
# case.toml -- the [output] parts only; the rest is an ordinary experiment
[output]
preset = "severe"

[[domain]]
grid_id = 1
# ... 3 km parent: takes the tree-wide "severe"

[[domain]]
grid_id = 2
# ... 1 km child
output = { preset = "minimal" }
```

```console
$ woof prep --source SOURCE ... --experiment-config case.toml \
      --output-root prepared
warning: d02 of case.toml: [output] preset=minimal drops ... so these
  render products can no longer be drawn from this run's history:
  composite_reflectivity needs REFL_10CM; refl needs REFL_10CM. ...

$ woof sim prepared --experiment-config case.toml --outdir out

$ woof render --engine rust --products 2m_temperature \
      --out png out/run-*/wrfout/wrfout_d02_*
render: 3 file(s) -> png

$ woof render --engine rust --products composite_reflectivity \
      --out png out/run-*/wrfout/wrfout_d02_*
woof render: every product you asked for needs a variable this run did
not write. ...
$ echo $?
2
```

To see what a given file can still draw:

```console
$ woof render --list-products out/run-*/wrfout/wrfout_d02_0*
```

## Where the vocabulary comes from

The names `[output]` accepts are the union of WOOF-ArWen's wrfout schema
tables, the Registry-transcribed physics history rows
(`woof/io/wrf_output_schema.py`) plus the writer's own metadata table,
so a physics scheme that adds a history field joins the vocabulary with
its schema row and nothing here changes. An unknown name is refused with
the whole valid set printed, because there is no other place to read it:

```
[output] history_drop of case.toml names 'QCLOUDD', which is not a wrfout
history variable.  Did you mean QCLOUD?  The valid set is: ACRUNOFF,
ALBOLD, ... ZTOP_PLUME.
```

Hail diameter diagnostics: `HAIL_MAXK1`, `HAIL_MAX2D`, `HAIL_MAXK1_RUN` and
`HAIL_MAX2D_RUN` are in metres; `HAILCAST_DIAM_MAX`, `HAILCAST_DIAM_MEAN`,
`HAILCAST_DIAM_STD`, `HAILCAST_RUNMAX` and `HAILCAST_DHAIL1` through
`HAILCAST_DHAIL5` are in millimetres. See [maximum hail diameter](HAIL-DIAMETER.md)
for the PSD criterion, supported distributions, history windows and verification.

## Surface solar fields

Beside `SWDOWN` (global horizontal irradiance), a run with radiation on
publishes WRF's surface solar fields under their WRF names, exactly when
the active scheme computes them:

| variable | units | written when |
|---|---|---|
| `SWDDNI` | W m-2 | the shortwave scheme computes a direct/diffuse split from its own solve: `ra_sw_physics = 4` (RTE+RRTMGP, the default, or `ra_rrtmg_variant = "rrtmg_legacy"`); or the radiation driver's Ruiz-Arias split for Dudhia (1) and GSFC (2) without an urban model. Direct-normal irradiance, WRF's `SWDDIR / COSZEN` on daylit columns, zero at night. |
| `SWDDIF` | W m-2 | same condition. Diffuse horizontal irradiance at the surface. |
| `COSZEN` | dimensionless | any radiation scheme is on. The cosine of the solar zenith angle at the radiation call (WRF's interval-midpoint sun), held between calls as WRF holds it. |

On a daylit column `SWDDNI * COSZEN + SWDDIF` is the scheme's surface
downward shortwave, which is `SWDOWN`. All three are held between
radiation calls, like `SWDOWN`; under `swint_opt = 1` the
per-step interpolated `SWDDNI`/`SWDDIF` are written instead.

Dudhia (`ra_sw_physics = 1`) and GSFC (2) shortwave compute no
direct/diffuse split of their own. WRF fills one with the radiation
driver's empirical Ruiz-Arias model, and WOOF writes that split as
`SWDDIR`, `SWDDNI` (`SWDDIR / max(COSZEN, 1e-4)`) and `SWDDIF` on those
runs, except on an urban run (`sf_urban_physics > 0`), which keeps the
urban model's own split and writes none of the three (see FORK.md,
"Ruiz-Arias direct/diffuse split"). The analytic proxy carries `COSZEN`
but neither `SWDDNI` nor `SWDDIF`. WRF flags `SWDDNI`/`SWDDIF` restart-only, so a
stock WRF wrfout carries them only through an `iofields_filename` add;
WOOF writes them with WRF's own schema (name, units, description,
stagger). They make the default full inventory larger than releases
before this one: `COSZEN` on every run with radiation on, and
`SWDDNI`/`SWDDIF` as well on a run with `ra_sw_physics = 4`, and
`SWDDIR`/`SWDDNI`/`SWDDIF` on a Dudhia or GSFC run without an urban model.

## Hub-height wind fields

Off by default. `[output] hub_wind = true` (the default heights 40, 80,
100, 120, 150 and 200 m above ground) or `hub_heights_m = [...]` turns on
an in-model diagnostic computed after every model step, with one
`hub_height` axis:

| variable | dimensions | meaning |
|---|---|---|
| `HUB_HEIGHT` | `Time, hub_height` | the configured heights, m above ground |
| `HUB_WINDOW_S` | `Time` | model seconds the MAX/MIN/MEAN window covers |
| `WSPD_HUB` | `Time, hub_height, south_north, west_east` | wind speed at the frame's valid time, m s-1 |
| `WDIR_HUB` | same | earth-relative direction the wind blows from, degrees |
| `WSPD_HUB_MAX` | same | maximum speed since the previous history frame |
| `WSPD_HUB_MIN` | same | minimum speed since the previous history frame |
| `WSPD_HUB_MEAN` | same | time-weighted mean speed since the previous history frame |

The window restarts after each history write, so a ramp within a
15-minute file shows up as `WSPD_HUB_MAX - WSPD_HUB_MIN`. `hub_sites`
also samples each site every `hub_sample_interval_s` (60 s by default)
into a `hubwind_d0N_<time>.nc` sidecar per history write. The `energy`,
`minimal`, `severe` and `windfarm` presets keep these fields.

The same diagnostic also writes the hub-height **scalars** when the
selection names them: the `windfarm` preset does, and so can
`history_vars`. `full` does not switch them on, because a full tape
already carries the volumes they are interpolated from. They are
instantaneous at the frame's valid time, computed when the frame is
written (after the step's microphysics), on the same `hub_height` axis:

| variable | units | meaning |
|---|---|---|
| `T_HUB` | K | air temperature: theta and pressure interpolated linear in z, then `theta (p / 1e5)^(R_d/c_p)` |
| `P_HUB` | Pa | full pressure |
| `RHO_HUB` | kg m-3 | moist air density `p / (R_d T (1 + 0.608 q))`, `q = qv / (1 + qv)` |
| `QV_HUB`, `QC_HUB`, `QR_HUB` | kg kg-1 | water vapour, cloud water and rain mixing ratios (moist runs) |
| `QNC_HUB` | kg-1 | cloud droplet number, where the microphysics carries it (the array `QNCLOUD` is written from) | The arithmetic, the
restart behaviour and what is not supported are in
[docs/energy-hindcast/hub-wind.md](../energy-hindcast/hub-wind.md).

## Per-level interval-mean wind fields

Off by default. `[output] level_wind_mean = true` (tree-wide, or on one
domain's `output = { ... }`) folds every completed model step into a
running window and writes, on every mass level:

| variable | dimensions | meaning |
|---|---|---|
| `LEVMEAN_WINDOW_S` | `Time` | model seconds the window covers |
| `U_LEVMEAN` | `Time, bottom_top, south_north, west_east` | time mean of `U` destaggered to the mass point, m s-1 |
| `V_LEVMEAN` | same | time mean of `V` destaggered to the mass point, m s-1 |
| `W_LEVMEAN` | same | time mean of `W` interpolated to the mass level (`0.5 (W[k] + W[k+1])`), m s-1 |
| `WSPD_LEVMEAN` | same | time mean of the horizontal speed `sqrt(u^2 + v^2)` at the mass point, m s-1 |

`U_LEVMEAN` and `V_LEVMEAN` are grid-relative, as WRF's `U` and `V`
are; rotate them to earth-relative with `SINALPHA`/`COSALPHA`
(`ue = u COSALPHA - v SINALPHA`, `ve = v COSALPHA + u SINALPHA`).
`WSPD_LEVMEAN` is the mean of the speed, not the speed of the mean, so
it is never below `sqrt(U_LEVMEAN^2 + V_LEVMEAN^2)`. Each step is
weighted by its own `dt`. The window covers `(T_previous_frame, T_frame]`
and resets after each history write; the cold-start frame (and the first
frame after a resume) has no step behind it and reports the
instantaneous values with `LEVMEAN_WINDOW_S = 0`. The window is not
checkpointed: a resumed run starts a fresh window at the restart time
(the hub-height rule, in
[docs/energy-hindcast/hub-wind.md](../energy-hindcast/hub-wind.md)).

The `full`, `severe` and `energy` presets keep these fields; `minimal`,
`windfarm` and `balloon` carry no such volume, and `level_wind_mean`
with one of them is refused (name the fields in `history_vars` instead).
With `full_history_interval_s`, the between-hours subset must keep them
(add them to `between_history_add`), because the window restarts at every
frame. `[tiles]`-streamed domains, ensemble member capture and nest
relocation are refused by name, as for the hub-height window. The
fields cost four float32 volumes of device memory per domain.

These are woof's own fields. WRF's nearest relatives are different:
`do_avgflx_em`'s `AVGFLX_RUM`/`AVGFLX_RVM`/`AVGFLX_WWM` are mu-coupled
fluxes on the staggered faces for offline transport, CLWRF's
`U10MEAN`/`V10MEAN`/`SPDUV10MEAN` are 10 m only, and the
`nwp_diagnostics` `W_MEAN` is one column mean of w between eta 0.5 and
0.8. Source: `woof/core/level_wind_diag.py`.

## Wind-farm power fields

Off by default. `[output] windfarm_turbines = "turbines.csv"` names a
CSV of turbines, one per row:

```csv
name,lat,lon,hub_height_m,rotor_diameter_m,turbine_type,rated_kw
wtg-01,55.02,2.02,100,115,E-115/3000,
wtg-02,55.03,2.04,120,150,generic,5000
```

`turbine_type` is a curve id (or any listed name) of the turbine library
`woof/data/energy/turbine_library.json`, whose `rotor_diameter_m` must
match the row's to within 1.5 m, or `generic` with `rated_kw` for a
parametric curve at the row's own rating and rotor. Lines starting with
`#` are skipped. A misspelt type, a repeated name, or a rotor whose lower
tip would be below ground is refused when the config is read. A relative
path is read beside the config file. `woof go` re-reads the config text
away from its directory, so give it an absolute path.

After every model step the diagnostic reads the model winds at each
turbine's nearest mass cell (the `hub_sites` placement rule), and
computes the IEC 61400-12-1 rotor-equivalent wind speed over ten
equal-height strips of the rotor disk (interpolated linear in height
like `WSPD_HUB`, weighted by area, with the veer to the hub wind). It
then applies the density correction `v_eq = REWS (rho_hub / 1.225)^(1/3)`
and reads the turbine's power curve and thrust coefficient at `v_eq`
(both zero above cut-out, with no hysteresis). On a GPU run this is one
CUDA kernel per step, with nothing copied to the host until a frame is
written. That costs about 0.06 ms per step on an RTX A6000, whatever the
grid size. The CPU and GPU give the same output words. Both cube roots
(the rotor-equivalent wind's and the density correction's) are
CORE-MATH's correctly rounded `cbrt`, transcribed for the device and the
host. `woof energy power` and the ramps product take the same root in
their density correction, so a corrected speed is the same word in all
three. It reads the resolved winds, so it runs with or without a
turbine-drag scheme. Without one,
the numbers are free-stream estimates. A turbine is diagnosed by every
domain that contains it. On a domain with none of them inside, the
diagnostic does not run. Each frame carries:

| variable | dimensions | meaning |
|---|---|---|
| `WINDFARM_WINDOW_S` | `Time` | model seconds the `POWER_FARM_MEAN` window covers |
| `REWS_TURBINE` | `Time, windfarm_turbine` | rotor-equivalent wind speed at the frame, m s-1 |
| `POWER_TURBINE` | same | electrical power at the frame, W (0 to the curve's rating) |
| `CT_TURBINE` | same | thrust coefficient at the frame (0 to 8/9) |
| `POWER_FARM` | `Time` | sum of `POWER_TURBINE` over the domain's turbines, W |
| `POWER_FARM_MEAN` | `Time` | time-weighted mean of that sum since the previous history frame, W |

The `windfarm_turbine` axis is in file order, without the turbines that
lie outside the domain. A `windfarm_d0N_<time>.nc` sidecar is written per
history write and names that axis. Per turbine it holds the name, type,
curve id, placement, hub height, rotor diameter, rating and cut-out, the
frame values `REWS`, `RHO_HUB`, `POWER` and `CT`, and over the window
`REWS_MEAN`/`REWS_MAX`, `POWER_MEAN`/`POWER_MAX` and `CT_MEAN`/`CT_MAX`.
It also holds `POWER_FARM`, `POWER_FARM_MEAN` and `POWER_FARM_MAX`. Its
`turbines_outside_domain` attribute lists the turbines left out. The
`windfarm`, `minimal` and `severe` presets keep the frame
fields. The window resets on a resume, as the hub-wind window does.
`[tiles]`-streamed domains, ensemble capture and nest relocation are
refused by name.

The diagnostic above reads the turbines' power curves at the resolved
wind; it does not slow the flow. The turbines' own effect on the flow is
the Fitch scheme, `wind_farm_scheme` `fitch` or `fitch_wrf` (WRF's
`windfarm_opt = 1` word for word; see [the wind-farm guide](../wind-farms.md)),
which writes this row on every domain where it runs:

| variable | units | meaning |
|---|---|---|
| `POWER` | W | each mass cell's turbine power from the last PBL call, summed over the cell's turbines (WRF's Registry.EM_COMMON:413 row under `fitch_wrf`); `Time, south_north, west_east` |

It is absent with the scheme off; `fitch` also writes upstream's per-turbine
and per-farm rows (`TURBINE_POWER`, `FARM_POWER`, ...). `POWER` is WRF's power-table value at the
hub-height wind of the model's own (waked) flow, so a farm's downstream
rows read less than its front row. The `windfarm` preset keeps it, and
`TURBINE_POWER`/`FARM_POWER`.

On hex (`woof hex forecast` with `--physics wind_farm_scheme=fitch_wrf
--physics wind_farms=FILE`) the frame
field is `power` (`Time, nCells`, W), and a woof turbine table also writes
the `windfarm_d01_<time>.nc` sidecar above beside every history frame. Its
window folds once per step, on the post-dynamics state before microphysics
(the instant the WRF-like core folds it). Its frame values come from that
frame's own `u_zonal`, `v_meridional`, `theta`, `pressure` and `qv`, at
the turbine's own cell. `grid_j` is 0 and `grid_i` is the cell index. The
first frame of a run or of a resume reports its own instant as the window.

## Solar-site PV power (non-WRF)

Off by default. `[output] solar_sites = "sites.csv"` names a CSV of PV
systems, one per row, read by `woof.solarfarm.read_sites`:

```csv
name,lat,lon,dc_kw,ac_kw,mount,tilt,azimuth
pv-a,35.02,-106.02,5000,4000,single_axis,,
pv-b,35.03,-106.04,2000,1600,fixed,25,180
```

Only `name`, `lat`, `lon` and `dc_kw` are required. Every other column
(tracker geometry, ground coverage ratio, bifaciality, transposition,
IAM, cell-temperature model, PVWatts or CEC single-diode DC, losses,
inverter, NREL snow, row shading) takes the utility default documented
in `woof/solarfarm/system.py` and `woof/solarfarm/data/pv_systems.v1.json`.
A bad row is refused with its line number when the config is read. A
relative path is read beside the config file.

After every model step the diagnostic gathers, at each site's nearest
mass cell (the `hub_sites` placement rule), the model's own float32
`SWDOWN`, `SWDDNI`, `SWDDIF` (the per-step interpolated pair under
`swint_opt = 1`), `T2`, `U10`, `V10`, `ALBEDO` and `SNOWNC`, plus
`SWDOWNC`/`SWDDNIC` and the FARMS trio `SWDOWN2`/`SWDDNI2`/`SWDDIF2`
when the run computes them. The device work is gathers only, so CUDA,
Metal and the CPU record the same words. At each history write the
window's series is turned into power on the host by
`woof.solarfarm.simulate` (float64, word for word with pvlib 0.13.1),
each sample stamped with its step's start. One domain guard sits on
top of pvlib. pvlib's Perez transposition divides by DHI, so a sample
with GHI = DHI = 0 while the sun is still up (zenith 89-90 degrees, just
after sunrise or before sunset) gives NaN POA in pvlib itself. Where GHI
is exactly 0 and DNI and DHI are finite, woof sets the plane-of-array
irradiance to exactly 0, so DC and AC power are 0 and the window means
stay finite. This does not change pvlib's physics. Any other NaN, such as a
NaN irradiance or air temperature, still reaches the power and the means. It needs a direct/diffuse
split from the scheme (`ra_sw_physics = 4`, RTE+RRTMGP or legacy
RRTMG), and is refused by name without one.

Nothing is added to the wrfout. A `solar_d0N_<time>.nc` sidecar is
written per history write with dimensions `site` and `sample`: per-site
name, placement and nameplates; `time` and `step_seconds`; the sampled
fields (`float`); the PV series `SOLAR_ZENITH`, `SURFACE_TILT`,
`SURFACE_AZIMUTH`, `AOI`, `POA_GLOBAL`, `POA_DIRECT`, `POA_BACK`,
`EFFECTIVE_IRRADIANCE`, `CELL_T`, `PDC`, `PAC`, `PCLIP` (`double`); the
step-weighted window means `GHI_MEAN`, `DNI_MEAN`, `DHI_MEAN`,
`POA_GLOBAL_MEAN`, `PAC_MEAN`; `ENERGY_AC` (Wh); and the domain's
`PAC_FARM`, `PAC_FARM_MEAN` and `ENERGY_AC_FARM`. Its
`wrf_equivalent` attribute says `none`: WRF has no PV conversion. Snow
coverage and the snowfall increment carry across windows; both restart
on a resume. `[tiles]`-streamed domains, ensemble capture and nest
relocation are refused by name.

On hex (`woof hex forecast --physics solar_sites=FILE`, or the
`solarfarm-1km`/`solarfarm-3km` rows of `woof hex regional`) the same
diagnostic runs on the engine's generic column seam and writes the same
`solar_d01_<time>.nc` sidecar beside every history frame. Each site goes
to the cell whose centre is nearest; a site off the mesh or in a
limited-area mesh's boundary cells is refused by name. `grid_j` is 0 and
`grid_i` is the cell index. A step is sampled after phase one of the
column physics (radiation, swint, surface layer, land surface), and a
step the backend rolls back is dropped. The window's last sample is the
frame's own `swdown`/`swddni`/`swddif`. `--physics solar_history=1` also
writes the hex frame fields `swddir` (W m-2, the surface direct beam on
the horizontal, WRF's `SWDDIR`), `coszr` (the radiation call's zenith
cosine) and `swdownc` (W m-2, the clear-sky surface downward shortwave
RRTMG and RTE+RRTMGP compute, WRF's `SWDOWNC`). It is off by default
because it adds output bytes. Same-host multi-card runs and local time
stepping are refused by name.

An MPAS v8.4.2 suite (`--physics-suite convection_permitting`, RRTMG
shortwave) writes the same sidecar from its own surface words, sampled at
the end of every step. `--physics solar_history=1` adds the MPAS fields
`swdnb`, `swddir`, `swddni`, `swddif`, `coszr` and `swdnbc` to its default
`output` stream. A window open at a checkpoint starts afresh on a resume.

## Wind maxima and gusts

With `nwp_diagnostics = 1` (`&time_control`, or the RunConfig key of the
same name) every domain folds six running maxima on every model step and
restarts them after each history write, so each frame carries the
extreme over the interval since the previous frame:

| variable | units | meaning |
|---|---|---|
| `WSPD10MAX` | m s-1 | maximum 10 m wind speed in the interval (WRF `nwp_diagnostics`). |
| `U10MAX` | m s-1 | 10 m U component at the instant of `WSPD10MAX`. |
| `V10MAX` | m s-1 | 10 m V component at the instant of `WSPD10MAX`. |
| `GUST` | m s-1 | maximum surface wind gust in the interval, NCEP UPP `CALGUST` method (PBL momentum mixed down). |
| `W_UP_MAX` | m s-1 | strongest updraft below 400 hPa in the interval (WRF `nwp_diagnostics`). |
| `W_DN_MAX` | m s-1 | strongest downdraft below 400 hPa in the interval (negative). |

They ride beside `UP_HELI_MAX`, are carried through checkpoints, and
are selected by the `minimal`, `severe` and `energy` presets (a preset selects them; it does
not switch the diagnostic on). The method, its sources and where WOOF
differs from WRF are in
[docs/energy-hindcast/gusts.md](../energy-hindcast/gusts.md).
