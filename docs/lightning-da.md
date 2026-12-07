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
  rate = count × (9 km² / block area) × (600 s / window).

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
* `read_increment_nc` reads a `woof var` bundle's `increment.nc`.

`T` is dry perturbation θ, so it equals the `thp` increment only when
`use_theta_m = 0` (the default).

Not yet shown:

* that a tree restart accepts every edited member;
* that diagnostics derived from `thp` and `qv` are refreshed on restore.

Run a smoke cycle before trusting a campaign.

## What is not here

* **GSI/HRRR lightning-to-reflectivity proxy (`convert_lghtn2ref`).** The
  `gsdcloud` source is LGPL-3.0, so it could only come in as an opt-in (see
  the fork's LGPL rule). It is not ported.
* **Per-step nudging inside the engine.** Upstream WRF 4.7.1 carries only
  Registry stubs for it (`nudge_lightning`, `ltg_dat`) and no code.
* **All-sky radiance assimilation.** `woof var` assimilates clear-sky
  radiances only.

## References

* Fierro, A. O., et al. (2012). Mon. Wea. Rev. 140, 2609-2627; ICAE 2014
  preprint: <https://www.nssl.noaa.gov/users/mansell/icae2014/preprints/Fierro_90.pdf>
* Wang, H., et al. (2017). Atmosphere 8(3), 55.
  <https://doi.org/10.3390/atmos8030055>
