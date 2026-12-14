# Lightning and IR cloud data assimilation (experimental)

These are the storm-scale analysis pieces for regions with no radar. In
southern Africa, the only real-time sensors that see convection are the
geostationary imager and the MTG Lightning Imager. None of the methods
below has been scored on a real case. Every threshold is a stated
assumption, and every receipt says so.

## Flash observations: `woof obs lightning`

```
woof obs lightning --flashes 'LI-2-LFL/*.nc' --grid wrfout_d01_... \
    --start 2026-02-09T12:00 --end 2026-02-09T12:10 --aggregate 3 \
    --out lightning_1200.nc
```

* `woof.obs.lightning.read_li_lfl` reads EUMETSAT MTG LI L2 flash files
  (LI-2-LFL; use the `CHK-BODY` files of each archive zip). Variables can
  sit at the root or in a `data` group. CF packing
  is undone, and `flash_time` is counted from 2000-01-01 unless the units
  attribute says otherwise. `--min-confidence` filters on
  `flash_filter_confidence`, but leave it unset. On 9 Feb 2026 over South
  Africa, about 85% of flashes carried 0 (with 5% at 0.052 and 10% at 1.0),
  and all three classes sat on the same storms. `read_flash_csv` takes any `time,lat,lon` table
  (ISO times or epoch seconds), so ground networks fit too.
* Flashes are counted per mass cell in the window [start, end). Cells are
  found with a nearest-neighbour search on the unit sphere. A flash farther
  than half a cell diagonal from every cell is outside the grid.
* `--aggregate N` sums N×N blocks and gives each cell its block's value.
  Fierro's rate is per 9 km², and a fine nest otherwise sees isolated
  flashes as single hot cells. Use about 9 km blocks: `--aggregate 3` at
  3 km, or 9 at 1 km.
* The output (`gpuwm-obs.lightning-grid.v1`) holds the raw counts and the
  rate scaled to the reference area and window:
  rate = count × (reference area / block area) × (reference seconds / window).
  The reference unit belongs to the product (`FLASH_RATE_UNITS`): MTG LI
  LFL and GLM use Fierro's 9 km² per 600 s. LI files name their product; a
  CSV table does not, so give `--product` or both `--reference-area-km2`
  and `--reference-seconds`. Otherwise the command refuses, naming what is
  missing. The file records where the unit came from (`unit_basis`).

Sources: MTG LI LFL comes from the EUMETSAT Data Store (free
registration). It is not in the public `bkr/geo`
or `bkr/obs` stores. GLM (Americas) is read by `woof obs glm`.

## Lightning nudging: `woof.da.lightning`

Fierro et al. (2012), with constants from Wang et al. (2017):

    Qv = A Qsat + B Qsat tanh(C X) [1 - tanh(D Qg^alpha)]
    A = 0.81, B = 0.2, C = 0.01, D = 0.25, alpha = 2.2

X is the gridded rate and Qg is graupel in g/kg. A point is changed only
when all of these hold:

* its temperature is between 0 and -20 C;
* its background RH is below 80%;
* Qg is below 3 g/kg;
* the target exceeds the current vapour.

Moisture is never removed. `qv_increment(state, rate)` returns the
`QVAPOR` increment and a receipt. `theta_m_increment` converts it for runs
with `use_theta_m = 1`.

Fierro applies the target at every model step through the 10-minute
window. A cycle that applies it once per 10 minutes at a restart gives a
weaker forcing. Use short legs.

**Pseudo-RH observations.** `pseudo_rh_reports` turns the same target into
FM-35 soundings: one per `thin_cells` block, at the block's most active
cell, on the gated levels only, with RH error `rh_error_pct`. Temperature
is written with QC -88 so that 3D-Var does not use it, while
`obs_wrfda.read_obs_ascii` still derives q from p, T and RH.
`woof.da.lightning.write_obs_gts` writes the pseudo soundings into one
`ob.ascii` with conventional reports (`woof.obs.wis2`). The variational
analysis then spreads the moisture through B, with balanced wind and mass.
WRFDA-style `check_max_iv` may reject large innovations; check the bundle's
`innovations` receipt.

## IR cloud analysis: `woof.da.satellite_cloud`

From one window channel (SEVIRI 10.8 µm; any imager scene from
`woof.obs.geo_icechunk.read_meteosat_scene`):

* `scene_to_grid` corrects parallax. A pixel colder than the surface takes
  its cloud-top height from the background column, then moves height ×
  tan(view zenith) toward the sub-satellite point (about 8-9 km for a 12 km
  top at 30°S under Meteosat 0°). Pixels are then averaged per cell; a cell
  with no pixel takes the nearest pixel within 4 km.
* `cloud_increments` clears and builds:
  - **Clearing.** Where BT ≥ skin temperature − 4 K, hydrometeors above
    1.5 km AGL are removed, and RH there is capped at 90%.
  - **Building.** Where BT < -20 C and the model has no ice, levels within
    15 K of the observed top are saturated and given 0.1 g/kg cloud ice.
    This marks a missing anvil or top. It does not build an updraft;
    lightning does that.

## Nested checkpoints: `woof.da.tree_increments`

`woof run --analysis` takes one grid and refuses nested runs. A nested cycle
instead edits the tree checkpoint set between legs.

* `apply_to_tree(checkpoint, {grid_id: {WRF name: array}}, out_dir)` maps
  WRF names to engine names (`T`→`thp`, `QVAPOR`→`qv`, …). It writes each
  edited member with `woof.ensemble.increments.apply_increments_to_checkpoint`,
  which applies the saturation cap and moment repair, and copies the
  unedited members.
* `read_increment_nc` reads a `woof var` bundle's `increment.nc`, or the
  file `woof var --increment PATH` writes beside a bundle inserted at once
  (analysis minus first guess, float64, the same form).

`T` is dry perturbation θ, so it equals the `thp` increment only when
`use_theta_m = 0` (the default).

First guesses: woof's full history frames (not `[output] preset =
"minimal"`, which drops analysis inputs) carry the vertical-coordinate and
base-state words (`DNW`, `RDNW`, `RDN`, `C1H`..`C4F`, `P00`, `T00`, `TISO`,
...) on every route, and `woof var` takes the default compressed (NetCDF-4)
frames as they are, making its own classic copy for the bundle. A cycle
reads its first guesses straight from the legs' `wrfout`.

Late nests: a nest whose `start_time` is after a leg's stop is carried
dormant (`NOT_STARTED`) through that leg's checkpoints and starts in the leg
that holds its timestamp, so the whole cycle runs on one prepared tree. A
start equal to a leg's stop is not opened at that stop: the next leg opens it
at its first boundary from the analysed parent, and the lightning heating
attaches to it as it opens. A nest dormant for the whole leg needs no
`dNN` windows; it and a delayed child of a one-way tree starting mid-leg are
left unheated and named under `unheated` in the heating receipt.

Shown on a smoke cycle (IFS, 4 members, d01/d02, 06-08Z): every edited
member is accepted by the tree restart. The checkpoint's stored `p`, `al`
and `alt` still describe the background after an edit. In the default mode
every RK stage re-diagnoses them from the prognostics before any tendency
reads them, so a step from the edited state is bit-equal to one from the same
state re-diagnosed first (`tests/test_edited_state_rediagnosis_gpu.py`,
moist). A strict (`GPUWM_WRF_EXACT=1`) checkpoint carries WRF's `muts` and
its first step reuses the stored diagnostics, so the checkpoint writer names
the edited fields in the header (`strict_mass_carriers.edited_fields`) and
the restore re-diagnoses `p`, `al` and `alt` (and `muts` when `MU` was
analysed) before that step (`tests/test_analysed_strict_checkpoint.py`).

## Lightning as reflectivity: the `gsi_lightning` opt-in

GSI's `convert_lghtn2ref` (NOAA-EMC/GSI `src/GSD/gsdcloud`, f5be29ce,
LGPL-3.0) is an explicit opt-in: `WOOF_ENABLE_GSI_LIGHTNING=1`, source
under `optional/gsi_lightning`, not in the wheels or the sdist, and default
code never imports it. The port matches the unchanged Fortran bit for bit
(`tests/test_gsi_lightning_parity.py`, 10 cases in GSI's summer and the
unreachable winter table).

What GSI does: on the RAP/HRRR/RRFS cloud analysis a preprocessor counts
NLDN cloud-to-ground strokes per analysis cell within ±10 min of the
analysis time. `convert_lghtn2ref` maps each cell with more than 0.1
strokes through a 30-entry table (`min(30, int(count))` strokes to a
column maximum of 30.1–43.7 dBZ; GSI hard-wires the summer table) and
spreads it from 750 m to 12 km above the ground with one of three
tabulated profiles, linearly interpolated in height. It merges with `max`
into the reflectivity the radar tendency is built from, after the
cone-of-silence fill. Columns without lightning stay no coverage
(-99999): no lightning is not evidence of no echo.

The adapter (`woof_gsi_lightning.adapter`) uses flashes per model mass
cell as strokes, times `--scale` (default 1). MTG LI and GLM count total
flashes, while NLDN counted CG strokes. `--scale-from glm` takes the scale
fitted from public data (see the next section). MTG LI has no fit yet. It takes `h_bk`
as the mid-layer height above ground from the prepared start state. With
no radar the field is the cone-filled reflectivity, so each window's
receipt sets `cone_filled: true` and the door skips its own cone fill.
Each receipt lists these assumptions.

Windows, then a heated leg of a nested cycle (`d01`/`d02` read
`<windows>/d01`, `<windows>/d02`):

```bash
WOOF_ENABLE_GSI_LIGHTNING=1 python optional/gsi_lightning/tools/lightning_ref_windows.py \
    --prepared PREPARED --flashes 'LI/*.nc' --out W/leg-1200 \
    --start 2026-02-09T12:00Z --window-minutes 10 --windows 1 --after-minutes 0
woof sim PREPARED --experiment-config exp.toml --outdir run-1200 \
    --restart CHECKPOINT_AT_1200 \
    --radar-heating-table '{"windows": "W/leg-1200", "window_minutes": 10,
                            "active_minutes": 10, "anchor": "restart"}'
```

`anchor = "restart"` makes the resumed leg its own forced period: its
windows end at the restart time plus n × `window_minutes`. Every leg must
pass the same table apart from `windows`, because the table (without
`windows`) is part of the restart identity. For an hourly leg, use
`--windows 6` and `active_minutes = 60`, or a single window of 60 min.
`--after-minutes 0` is the real-time choice. GSI's own window is
`--before-minutes 10 --after-minutes 10`.

### Calibrating the flash-to-stroke scale

`woof.obs.lightning_calibration` measures the scale from public data:

```bash
python -m woof.obs.lightning_calibration fit-glm --nldn-dir CACHE \
    --day 2026-06-19 --day 2026-06-23 --day 2026-07-05 --day 2026-07-18
```

- **Ground truth.** NCEI's daily NLDN tile counts
  (`pub/data/swdi/database-csv/v2/nldn-tiles-YYYYMM.csv.gz`): Vaisala NLDN
  "lightning strikes" per 0.1° tile per UTC day. They are public; NLDN's
  point data are not.
- **Satellite.** GOES-19 GLM L2 LCFA from the public `noaa-goes19` bucket.
  Every 20-second file of the day is streamed (4320 files, about 2 GB),
  good-quality flashes only, each placed in NCEI's tile by its centroid and
  counted on the UTC day of its first event. A day with fewer than 4000
  files is refused, because a gap would read as missing lightning.
- **The fit.** Tiles are summed into 1° blocks, so GLM's parallax and
  navigation offsets of a few km do not decide which tile a flash lands in.
  Blocks in 105-75° W, 25-45° N (near GOES-East nadir, where NLDN's
  detection is best) with at least 50 GLM flashes in the day are kept,
  including those where NLDN saw nothing. The scale is the pooled ratio
  ΣNLDN / ΣGLM over the kept block-days.

The four cases are the most active days of June and July 2026 in that box.
The fitted scale for `glm`, in `STROKE_SCALES`, is:

| day (UTC) | 1° block-days | GLM flashes | NLDN strikes | scale |
|---|---|---|---|---|
| 2026-06-19 | 258 | 854,598 | 236,132 | 0.276 |
| 2026-06-23 | 192 | 528,707 | 163,805 | 0.310 |
| 2026-07-05 | 373 | 886,997 | 209,342 | 0.236 |
| 2026-07-18 | 296 | 546,554 | 166,933 | 0.305 |
| **pooled** | 1119 | 2,816,856 | 776,212 | **0.276** |

Per-block ratios have quartiles 0.15, 0.24 and 0.38. Every kept block had
some NLDN lightning. So about one NLDN CG strike per 3.6 GLM flashes, with
the four days between 0.24 and 0.31.

What the number does and does not say:

- **Units.** It converts GLM flashes into the units of NCEI's tiles. NCEI
  calls them "strikes" and does not say whether they are flashes or
  strokes. A CG flash has 2-3 strokes on average, so if the tiles count
  flashes, GSI's stroke table would want about twice this scale.
- **Variability.** It is an average over storms, day and night. GLM's
  detection efficiency varies with time of day, view angle and storm
  (thick cloud hides the optical pulse), and so does the intra-cloud to
  CG ratio. The spread across cases is the uncertainty to quote.
- **Rate dependence.** GSI's table reads a 20-minute count on 13 km cells.
  A daily ratio carries over only if the ratio does not depend on the flash
  rate. That is assumed, not measured.
- **MTG LI.** LI has no public ground counts in its field of view, so
  `--scale-from mtg-li-lfl` is refused by name. The next step would be to
  cross-calibrate GLM and LI over their overlap (the Atlantic and eastern
  South America) and chain that to this fit.

Nothing reads the scale by default. `--scale` stays 1 unless
`--scale-from` is given, and the window receipts record `scale_basis`.
WRFDA's lightning lane assimilates flash rates in its own units and never
uses it.

## Lightning in `woof var`: WRFDA's pseudo-observations

`woof var --lightning-obs` (and `--fgat-lightning-obs` per slot, for FGAT
and 4D-Var) assimilates flash rates variationally as WRFDA's
`use_lightningobs` does: `w`, divergence and saturated-`qv`
pseudo-observations, checked against compiled WRFDA 4.8.1.
`woof var-lightning-obs` turns the same flash files into WRFDA's
`ob.lightning`. See [docs/var.md, "Lightning"](var.md#lightning-opt-in-experimental).
It is independent of the nudging and the GSI proxy above.

## What is not here

* **Per-step nudging inside the engine.** Upstream WRF 4.7.1 carries only
  Registry stubs for it (`nudge_lightning`, `ltg_dat`) and no code.
* **All-sky radiance assimilation.** `woof var` assimilates clear-sky
  radiances only.

## References

* Fierro, A. O., et al. (2012). Mon. Wea. Rev. 140, 2609-2627; ICAE 2014
  preprint: <https://www.nssl.noaa.gov/users/mansell/icae2014/preprints/Fierro_90.pdf>
* Wang, H., et al. (2017). Atmosphere 8(3), 55.
  <https://doi.org/10.3390/atmos8030055>
