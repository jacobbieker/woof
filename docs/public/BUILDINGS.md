# Buildings and other obstacles

This page describes the fork's opt-in building data: how building heights are
read from national lidar, GEM-15, GHSL and open footprint datasets, how they
are reduced to the model grid, and what the result is used for. Nothing here
is a WRF default and nothing runs unless you ask for it.

By default `woof buildings` reads only sources that are not ODbL: national
lidar (Scotland, England; Open Government Licence v3.0), then GEM-15 (CC BY
4.0), then GHSL BUILT-H (CC BY 4.0). Overture, Microsoft and OpenStreetMap
footprints (ODbL 1.0) are read only with `--allow-odbl`. See
[the height chain](#the-height-chain---heights) and [Licences](#licences).

## What the product holds

`woof.static.buildings` writes one NetCDF per model domain
(`schema = "woof-buildings.v1"`), on the model's mass grid:

| variable | meaning |
|---|---|
| `lambda_p` | building plan area fraction |
| `mean_height`, `std_height` | plan-area-weighted mean and standard deviation of building height (m) |
| `lambda_b` | building surface area (roofs plus walls) per plan area |
| `frontal_x`, `frontal_y` | frontal area index for flow along the model x and y axes (windward wall area per plan area) |
| `frontal_d45`, `frontal_d135` | the same for flow along the diagonals +x+y and +x-y, projected from each wall's own orientation |
| `bldg_hist(bin)`, `bldg_hbin(bin)` | plan area fraction of buildings in each height bin, and their mean height; bins are 2 m to 20 m, 5 m to 100 m, 10 m to 300 m, then 300-400 m (`bin_edges`) |
| `hi(15)` | fraction of building plan area in BEP's 5 m height classes (5, 10, ... 75 m; nearest class) |
| `URB_PARAM(132)` | the NUDAPT block WRF 4.7.1's real init reads |
| `sampled_area` | known (non-hole) ground under each cell, m2 |

`URB_PARAM` is filled at exactly the indices `module_initialize_real.F`
(lines 3182-3215) reads: 91 `LP_URB2D`, 92 `MH_URB2D`, 93 `STDH_URB2D`,
94 `HGT_URB2D`, 95 `LB_URB2D`, 96-99 `LF_URB2D` (the wind sectors of
`module_sf_urban.F`, chosen by `atan2(U10, V10)`: 1 north-south flow,
2 flow along +x+y, 3 east-west flow, 4 flow along +x-y) and 118-132
`HI_URB2D`. Every other index is zero. A raster carries no
building identity, so `MH_URB2D` is the plan-area-weighted mean, the same as
`HGT_URB2D`; NUDAPT's index 92 is a per-building mean.

## Using it in the urban schemes (`urban_param_file`)

Set `urban_param_file` on a domain (with `sf_urban_physics` 1, 2 or 3) to
a `woof-buildings.v1` product, a `geo_em` or a `met_em` on that domain's
own mass grid. woof then does what WRF 4.7.1 does with `URB_PARAM`
(`woof.core.urban_param`):

- **The split** (`module_initialize_real.F:3189-3215`): LP, LB and HGT for
  every option; MH, STDH and the four LF sectors for the single-layer UCM
  (option 1); the 15 HI bins for BEP and BEP+BEM (options 2 and 3).
- **urban_var_init's keep/zero rule** (`module_sf_urban.F:2788-2833`): an
  urban column keeps the morphology when `HGT_URB2D > 0`; otherwise it is
  zeroed and the column runs on the URBPARM table, as in WRF. Columns that
  are not urban are zeroed.
- **The SLUCM's NUDAPT arm** (`module_sf_urban.F:649-788`, where
  `MH_URB2D > 0`): building and street widths from the gridded fractions,
  the frontal-area sector chosen by the wind, Macdonald roughness and
  displacement, and the sky-view factor. It is transcribed into the CUDA
  and Metal kernel and matches a gfortran build of WRF's own routine bit for
  bit (`tests/test_urban_ucm_nudapt_parity.py`).
  The coupled `after_lsm` path (Noah and Noah-MP) is also compared word
  for word against the compiled CPU twin of the same source, with and
  without a file (`tests/test_urban_ucm_coupled_twin.py`).
- **BEP and BEP+BEM** already carried WRF's gridded-morphology branches
  (`param`, `icBEPHI_XY`). They now receive the file's LP/LB/HGT/HI.

`FRC_URB2D`: a `geo_em`/`met_em` carries one, and it replaces the route's
urban fraction after real.exe's fill (0 on an urban category becomes 0.9).
The woof product has none, so the route's fraction is kept.

Refused before any physics runs, with the reason named:

- a grid that is not the domain's (shape, latitude/longitude and DX/DY
  where the file carries them), or more than one time;
- missing or non-finite values on an urban column with `HGT_URB2D > 0`
  (a column whose HGT is masked is zeroed and runs on the table, as in WRF);
- a file on which real.exe would reclassify a column to urban
  (`FRC_URB2D >= 0.5` on a non-urban category). woof has already built the
  land surface from the route's land use by then, so it cannot match this.
  Run from a `wrfinput` that real.exe made, or give a file without
  `FRC_URB2D`;
- for option 1, morphology on which WRF's own NUDAPT arm goes non-finite:
  `LP` outside (0, 1), an `LF` sector <= 0, or a negative `LB` or `STDH`;
- `urban_ucm_generation = "wrf_480"` (that column has no NUDAPT arm),
  `sf_surface_mosaic = 1` with option 1 (the mosaic urban tile calls the
  column without the morphology), and `sf_urban_physics = 0`.

**One deliberate difference from WRF.** WRF picks the LF sector from
`ATAN2(U10, V10)` *before* `urban` writes U10/V10 (they are `INTENT(OUT)`),
so it reads whatever the caller's variables held: in the Noah driver, the
previous column's 10 m wind. That read is undefined, so woof uses the
column's own lowest-level wind, `ATAN2(U1, V1)`. The oracle sets `U10 = U1`,
`V10 = V1` before each call, so the comparison grades exactly that choice.
The arm's `ELSEIF (SW.lt.0.0.or.BW.lt.0.0)` width branch
(`module_sf_urban.F:693`) also reads two values before they are written.
It assigns exactly what the `ELSE` assigns (the table's first widths), so
WRF's result does not depend on that read, and woof folds the two arms
into one.

Without `urban_param_file` the run is byte-identical to before, in fast and
strict numerics, on CUDA and Metal (`tests/test_urban_param_runs.py`).

The file's attributes carry the sources used, their licences and their
attribution strings, and a receipt of the filters and counts.

## Inputs

**GEM-15 heights.** Building height is GEM-15's surface model minus its
terrain model (`dsm - dtm`, 15 m; the windows come from the existing
`gem15-dsm` / `gem15-dtm` range reader, `woof.static.gem15`).
`ndsm_heights` keeps heights between 2.5 m and 400 m and then applies the
optional filters below. Trees are the main thing these filters try to remove:

- a canopy-spread test: a pixel whose within-pixel spread (for example
  GEM-15's `dsm_percentile_95 - dsm_percentile_5`) is more than half its
  height is rejected, because roofs are flat and tree crowns are not;
- a footprint mask: only pixels inside known footprints are kept;
- a minimum object area (200 m2 by default; one 15 m pixel passes).

GEM-15 is an experimental preprint dataset. Its own paper says buildings
taller than about 50 m are poorly captured, and its regional offsets of
several metres are not corrected.

**Footprints.** `read_footprints` reads a GeoJSON FeatureCollection or a
GeoParquet file with WKB geometry. It decodes the WKB itself, so it needs no
shapely or GEOS. A building's height is taken from the first of these that
exists:

1. its `height` attribute;
2. the median GEM-15 nDSM height over its pixels;
3. its storey count (`num_floors`, `building:levels` or `levels`) times
   3 m;
4. a default height, if you give one.

A building with none of these is dropped and counted in the receipt. Where
footprints overlap, the taller one wins, whatever their order; each
footprint's nDSM median is taken over its own pixels, including those
another footprint covers. When an nDSM median supplies a height, the nDSM's
source (GEM-15) is recorded with its licence and attribution. A GeoParquet
file with no `crs` key is in OGC:CRS84, as the GeoParquet spec says; an
explicit `"crs": null` (unknown) is refused, and a PROJJSON definition
without an authority id is kept whole. woof downloads
footprints from one provider only, Overture Maps (`--overture`, below);
for any other source export the area you need with the provider's own tools
(for example an OSM extract) and pass the file.

**Combining.** `aggregate` takes any number of height rasters. Rasters on
one pixel lattice (same CRS, pixel size and alignment, such as adjacent
GEM-15 windows or a footprint burn on a GEM-15 window's grid) are mosaicked
first: where two know the same pixel the taller wins, and walls across the
tile seams are counted once. Rasters on different lattices must lie at
least one model cell apart: `aggregate` refuses an overlap (that ground
would count twice) and a shared seam (the walls along it would be lost),
comparing the model cells each raster's outline reaches, so a rotated
or curved raster is judged by its true shape. A raster off the domain is
ignored. Only rasters that sample some cell, and only footprints that
show in the burn, are credited as sources. An nDSM must sit on the footprint
raster's own lattice, and georeferenced footprints cannot burn onto the
model plane (`crs=None`). It then supersamples each raster until each model cell holds at
least nine samples, and assigns each pixel to a model cell by its centre. Walls (height steps between
neighbouring pixels) go to a cell by their midpoint. A WRF domain is read
through its own projection (`ProjectionGrid`); idealised cases use the model
plane (`CartesianGrid`, `block_raster`). Holes (NaN) count as neither
building nor open ground.

## The height chain (`--heights`)

`--heights auto` (the default) builds one height raster from these sources,
in this order. Each source fills only the pixels the ones before it left
unknown, so a coastal or border domain gets lidar where it is published and
the next source elsewhere:

1. your own surface and terrain models (`--ndsm DSM,DTM[:SOURCE]`, one grid
   per pair, for example from the USGS 3DEP point clouds, which are public
   domain but have no national surface-model product);
2. national lidar, `DSM - DTM` on a British National Grid lattice at
   `--resolution`, but no finer than 1 m:
   - Scotland: the Scottish Public Sector LiDAR, phases 1-6, read anonymously
     from the AWS Open Data bucket `srsp-open-data` (Cloud-Optimized
     GeoTIFFs, 50 cm or 1 m), newest phase first;
   - England: the Environment Agency LIDAR Composite 1 m last-return DSM and
     DTM, from the EA's public WCS;
3. GEM-15 (`gem15-dsm - gem15-dtm`, 15 m), unless GEM-15's producer excludes
   or offsets the area (Russia, China, Mongolia, Greenland, Antarctica, India
   and a band around it);
4. GHSL: GHS-BUILT-H R2023A net building height (2018) with GHS-BUILT-S
   R2023A built surface (2020), 100 m, read anonymously from the AWS Open Data
   bucket `jrc-ghsl`. Each 100 m cell's built surface becomes one centred
   block of 10 m sub-pixels at the cell's height, so plan area fraction and
   mean height are GHSL's. The walls and frontal areas are those of that one
   block, a coarse stand-in.

The lidar and GHSL reads are cached under `--cache` (`--offline` reads the
cache only). Under `auto`, a source that cannot be read (offline and not
cached, or the network) is skipped with a warning and a
`height_chain_skipped` line in the receipt. `height_chain` in the receipt
lists each source and the pixels it filled; the product credits only the
sources that filled some.

`--heights` can also name one source alone: `scotland-lidar`, `ea-lidar`,
`gem15` (the product's heights before this chain existed), `ghsl`, or
`none` (footprint attributes and storeys only; `--no-gem15` is the older
spelling). `--heights 3dbag` reads the 3DBAG LoD 1.2 footprints of the
Netherlands from its WFS (CC BY 4.0), with height = `b3_h_70p -
b3_h_maaiveld` (roof 70th percentile above the building's ground). It is
not part of `auto`, because its coverage stops at the Dutch border.

Google Open Buildings v3 polygons and 2.5D Temporal heights (CC BY 4.0;
woof takes the CC BY offer of this dual-licensed data) cover Africa, South
and South-East Asia, Latin America and the Caribbean only, not Europe or
the United States. woof does not fetch them yet; pass v3 polygons as a
footprint file (`--footprints PATH:google-open-buildings`).

On 50 m cells over Edinburgh's Old Town (a 12 x 12 domain, December 2026),
the Scottish lidar gives a plan area fraction of 0.46 and a median cell
height of 11.8 m. GEM-15 alone gives 0.73 and 7.9 m, because its 15 m pixels
spread roofs over the streets. Over the Strand in London, EA lidar gives 0.44
and 17.6 m, and GEM-15 gives 0.67 and 12.3 m. The lidar is a surface model, so
trees of more than 200 m2 can pass the nDSM filter as buildings. Give
footprints to keep them out.

## Building the product for a domain (`woof buildings`)

```bash
woof buildings --namelist namelist.wps --domain 4 \
    --footprints buildings.geojson:user --output buildings_d04.nc
```

The command reads one domain of a WPS namelist (the innermost by default)
and writes its product. `--footprints PATH[:SOURCE]` names a footprint file
and its source (`osm`, `overture`, `microsoft`, `google-open-buildings`,
`3dbag`, or `user`); repeat it for more files. `osm`, `overture` and
`microsoft` are ODbL 1.0 and need `--allow-odbl`; without it the command
refuses and names the attribution the product would carry. The footprints are read over the domain
plus a two-cell halo and burned on one UTM lattice at a quarter of the grid
spacing, but no coarser than 5 m (`--resolution`). A lattice of more than
150 million pixels is refused; pass a coarser `--resolution` for a large
domain, knowing that footprints much smaller than a pixel are lost or grown
to it. The height chain (above) is read under the same box into the
high-resolution terrain cache (`--cache`, `--offline`):

- with footprints, the chain only supplies the nDSM median for footprints
  that have no `height` attribute; only footprints become buildings, so
  trees and bridges in the nDSM do not;
- without footprints, the filtered nDSM is the product (objects under
  `--min-area`, 200 m2 by default, are dropped); GEM-15 cells on either side
  of a UTM zone edge are resampled onto one 15 m lattice;
- `--heights none` (or `--no-gem15`) uses the footprints' own heights and
  storeys only.

**Overture Maps door (`--overture [RELEASE|latest] --allow-odbl`).** Overture
is ODbL 1.0, so the door needs `--allow-odbl`. The command fetches
the Overture `buildings` theme, type `building`, for the domain plus a halo
of four cells and about 100 m, and adds it as an `overture` footprint file
(it combines with `--footprints`). It reads the public release
(`s3://overturemaps-us-west-2/release/<release>/theme=buildings/type=building/`)
anonymously through pyarrow's S3 filesystem, filters on each row's `bbox`
struct so only matching row groups are read, and keeps `id`, the WKB
geometry, `height` and `num_floors` (`sources` is read for the sidecar's
counts and not stored in the GeoParquet). A bare `--overture` or
`latest` takes the newest release under the bucket's `release/` prefix; an
id such as `2026-11-18.0` pins one. The result is a GeoParquet file
(`overture-buildings-<release>-<box hash>.parquet`, OGC:CRS84) with a JSON
sidecar of the same name under `<cache>/overture/` (`--cache`, by default
the high-resolution terrain cache). A second run with the same release and
box reads the cache; an explicit release uses no network, and `latest` lists
the bucket first, falling back to the newest cached release (with a note on
stderr) if the listing fails. `--offline` never touches the
network: it uses the cached file (the newest cached release for `latest`)
and refuses with a message if there is none. The sidecar records the release,
box, S3 path, fetch time, footprint count, the footprints per
`sources[].dataset` and per source licence; the receipt in the product
carries it as `overture`.

Licences: the theme is ODbL 1.0 and woof attributes it "© OpenStreetMap
contributors, Overture Maps Foundation". Individual records can come from
other datasets under their own licences (for example Esri Community Maps
contributors and Google Open Buildings under CC BY 4.0, Microsoft Global ML
Building Footprints under ODbL); read the per-dataset and per-licence counts
in the sidecar and see <https://docs.overturemaps.org/attribution/> before
you publish a product or database derived from it. woof ships no Overture
data. The first fetch of a small box took about five minutes
(it reads the footers of the release's 512 files); later runs use the cache.
This is a known cost, not yet optimised. Without a pyarrow that has S3
support the command refuses and says so. Releases are large; the box keeps the download to the row groups
under it.

The receipt is printed and stored in the product. It gives the box, the
GEM-15 windows, and for each footprint file where every height came from
(attribute, GEM-15 median, storeys, default, or dropped). GEM-15 is named
as a source only when a building whose height it gave shows in the domain.

**Towers, crowns and spires (`--overture-parts`, on by default with
`--overture`; `--tall-bins`, off by default).** Since parts became the
default, a product built with `--overture` differs from (and hashes
differently to) one built before; `--no-overture-parts` builds the earlier
buildings-only product. Overture splits a tall
building into a `building` row and `building_part` rows. In midtown Manhattan
the building row is often only the podium: Penn 1 is tagged 6.6 m and has a
229 m part; 30 Rockefeller Plaza is 10 m with a 260 m part; the Chrysler
Building row has no height at all, and GEM-15 reads about 10 m over its
footprint because its 15 m pixels average the tower with the street. The
spires are in the parts (Chrysler 319 m, a 1 m2 part; Empire State 443.2 m,
55 m2; One World Trade 541 m, 26 m2), not in the building rows.

- `--overture-parts` (implied by `--overture`) also fetches the `building_part` type for the same box
  and release (`overture-building-parts-<release>-<box hash>.parquet`, its
  own cache entry; the buildings entry is untouched; receipt key
  `overture_parts`). The parts are a second layer that replaces the
  buildings under it: where a part shows, its own `height` (else storeys x
  `--storey-height`; a part with neither is ignored, never given a GEM-15 or
  default height) is the pixel's height, the tallest part wins where parts
  overlap, and the building keeps its own height only where no part covers
  it. A part is burnt as a column from the ground (`min_height` is not
  used; the parts of one tower stack). The receipt of each footprint file
  gets a `parts` entry (parts, with height, shown, ignored).
- `--tall-bins` replaces the default top bin (300 to 400 m, with everything
  taller clipped into it) by 20 m bins to 600 m and one each to 800 and
  1000 m. Each bin's mean height is exact, but a bin's cells share that
  mean, so without it a 541 m mast is averaged into the roof beside it
  and disappears. The product has 63 height bins instead of 47.
- A GEM-15 hole is already treated as missing, not as zero: NaN pixels are
  left out of a footprint's median and a footprint with no known pixel falls
  through to storeys. The Empire State footprint has a 2-pixel hole at its
  core; that does not matter once it has an attribute or parts.

What a spire is in the product: the 5 m footprint lattice counts a pixel by
its centre, so a part under a pixel (the 1 m2 Chrysler tip) is not
resolved, and the rest is a few pixels of plan area in a high bin. In a 50 m
cell (2,500 m2) the mast of One World Trade is 1% of the plan area at
541 m, and the Empire State mast 1% at 443 m; the 282 m crown of the
Chrysler Building is 8%. The solid test is plan fraction >= 0.5 of the
layer, so a spire stays porous: the layer carries 1-8% volume, and form
drag from the frontal area index of its walls (`Cd a_f |U|`), with no face
blocked. That is the right answer for the method: a spire is mostly air,
and blocking a whole 50 m column to 541 m for a 3 m mast would be wrong by
a factor of 100 in volume. The tower itself, which fills the cell, is solid
up to its roof.

Midtown and downtown Manhattan (a 6 x 7 km box, Overture 2026-11-18.0, GEM-15
on), the highest layer holding any building volume within 75 m of each
tower (porous: plan fraction above 0; solid: at least 0.5):

| tower (known top) | | buildings only (`--no-overture-parts`) | parts + `--tall-bins` |
|---|---|---|---|
| Chrysler (319 m) | 50 m, porous / solid top | 250 / 140 m | 290 / 170 m |
| Chrysler (319 m) | 25 m, porous / solid top | 210 / 200 m | 290 / 220 m |
| Empire State (381 m roof, 443 m mast) | 50 m | 450 / 440 m | 450 / 110 m |
| Empire State | 25 m | 450 / 440 m | 450 / 330 m |
| One World Trade (417 m roof, 541 m spire) | 50 m | 420 / 410 m | 550 / 420 m |
| One World Trade | 25 m | 420 / 420 m | 550 / 420 m |

The buildings-only Empire State and One World Trade tops are the building rows'
attributes (443.2 m and 417 m, over the whole footprint), which also
overstates the volume: the buildings-only Empire State is a 443 m box over its
whole 14,000 m2 footprint, while the parts give its setbacks (320 m over 1,150 m2,
330 m over 770 m2, 390 m over 143 m2, 443 m over 55 m2). The parts solid top
of 110 m at 50 m is the cell-mean effect: the 0.5 threshold is reached only
where setbacks fill half a 50 m cell, and the 330 m flat part fills about a
quarter of the central cell. Taken over the whole box the parts remove 4% of the
building volume (427 against 444 million m3 at 50 m, 25 m alike), and
have fewer solid cells aloft and more porous ones (50 m: solid cells in the
100-110 m layer 209 to 114, porous 1,360 to 1,474). The Chrysler remains
at 290 m, not 319: the 319 m part is 1 m2 and the next part is the 282 m
pyramid; the stepped crown is 8% of a 50 m cell.

The older check, solid-cell tops against the building rows' height tags
(r 0.88, bias -12 m at 50 m; r 0.98, bias -1.3 m at 25 m, 1,577 and 1,622
footprints of at least 2,500 m2), is not the right yardstick for a building
with parts, because the tag can be the podium. For buildings with no
parts it is unchanged to within the neighbouring-parts effect (50 m: r 0.89
against 0.86, bias -7.8 against -8.2 m; 25 m: r 0.96 against 0.93, bias
-0.7 against -0.8 m); for those with parts, the tops now follow the parts
(25 m: r 0.84 against the tallest part, from 0.73).

### The grey zone: one map, split building by building (`--split-resolved`)

Between about 50 and 500 m a grid sees the large buildings whole and the
small ones only as texture. Giving the whole product to both
`obstacle_file` and `urban_param_file` would count every building twice:
its drag and heat in the obstacles and again in the canopy scheme.
`--split-resolved N` (opt-in) splits one product in two, building by
building:

```bash
woof buildings --namelist namelist.wps --domain 3 --split-resolved 2 \
    --output d03_resolved.nc --subgrid-output d03_subgrid.nc
```

- A building is a block of building pixels joined edge to edge. A
  terrace or a courtyard block is therefore one building, and every wall
  belongs to exactly one building. Pixels that touch only at a corner
  share no wall and are two buildings.
- A building is resolved when the square root of its plan area is at least
  `N` grid spacings (`sqrt(dx dy)`). Resolved buildings go to `--output`
  (name it in `obstacle_file`). The rest go to `--subgrid-output`, whose
  `URB_PARAM` the urban scheme reads (name it in `urban_param_file`).
- Each building pixel goes to one product only. Open ground stays open in
  both, and unknown pixels stay unknown in both. So both products sample
  the same ground, and every sum the product takes adds up: resolved plus
  sub-grid is the whole. This covers plan area, wall area, frontal area
  in the four directions, and building volume by height bin.
- Both receipts carry the split (`urban_split`: the threshold, building
  counts, a shared `pair` id, and each file's `role`). They also carry the
  drag and heat budget, for each term: the whole, the resolved and
  sub-grid parts, the resolved share, and the closure for the domain and
  for the worst cell. Frontal area is the drag term that both schemes
  read. Plan area, wall area and volume are the surfaces that exchange
  heat and the mass that stores it. If the budget does not close to
  1e-5, the split is refused.
- The limits are the single products, word for word. With nothing
  resolved (a large `N`), the sub-grid product's planes and `URB_PARAM`
  are the unsplit product's, and the obstacle product holds no building.
  With everything resolved (`N = 0`), the reverse holds.
- WRF-route domains only. `--hex-mesh` refuses the split.

Drag across a grid ladder (`tests/test_building_split.py`): an idealised
3 km city of 100 detached buildings, 8 to 250 m across, split at `N = 2`.
The domain's frontal area is the same 262,057 m2 at every spacing from
50 to 500 m, and it closes exactly (0 in every term and every cell).
Only the share moves, and it falls steadily as the grid coarsens. The
resolved share of frontal area is 0.70 at 50 m (32 buildings) and 0.39
at 100 m (13). From 150 m on it is 0: no building there is 300 m across.

A column whose buildings are all resolved has no sub-grid building left
(`HGT_URB2D = 0`). On an urban land-use column, `urban_var_init` would then
fall back to the URBPARM table morphology, and the table's buildings would
sit on top of the resolved ones. `urban_scale_opt = 2` (below) runs the
pair without that fallback.

### One scheme per column (`urban_scale_opt`)

`urban_scale_opt` (per domain, opt-in, needs `sf_urban_physics = 1`, `2`
or `3`) makes each column's buildings the business of one scheme
(`woof/core/urban_scale.py`):

- `urban_scale_opt = 1` is the per-domain rule.
  - A domain whose larger spacing is above `urban_scale_dx_m` (default and
    maximum 500 m) runs the canopy scheme alone on `urban_param_file`, and
    obstacles are refused there.
  - A domain at or below the threshold runs the obstacles alone on
    `obstacle_file`, and `urban_param_file` is refused there. The canopy
    scheme still runs tree-wide, but it gets `FRC_URB2D = 0` on every
    column where the obstacle product has a building, so the column is
    the natural surface under resolved buildings.
- `urban_scale_opt = 2` runs one split's two halves on one domain: the
  resolved product in `obstacle_file` and the sub-grid product in
  `urban_param_file`. The receipts' pair ids and roles must match. A
  column whose buildings are all resolved gets `FRC_URB2D = 0`. A column
  with any sub-grid building keeps its urban fraction and its sub-grid
  morphology.

The fractions are set once on the host when the urban model initialises,
on CUDA and Metal alike. The canopy kernels are unchanged, since they
already run nothing on a column with no urban fraction. Both limits are
the single-scheme runs word for word (`tests/test_urban_scale.py`, 3
physics steps). With nothing resolved, option 2 equals the canopy scheme
alone on the unsplit product, and so does option 1 above its threshold.
With everything resolved, option 2 equals option 1 below its threshold.
Urban land-use columns where the product has no building keep WRF's table
morphology in every case, as `urban_param_file` alone does.

Limits. `sf_urban_physics` is a tree-wide key, so BEP and BEP+BEM (which
need a PBL scheme) still cannot run on a tree whose LES nests have none.
Under option 1, such a tree uses the single-layer UCM. The obstacles
exchange heat only through `obstacle_heat_opt`.

## Resolved obstacles in the model (`obstacle_opt = 1`)

On an LES or other high-resolution domain (grid spacing up to 500 m;
in practice a few metres) the product can be resolved by the dynamics.
Set it per domain:

```toml
[[domain]]
obstacle_opt = 1
obstacle_file = "buildings_d03.nc"   # made on this domain's mass grid
```

The method is a porous immersed obstacle. It is a hybrid of the volume
penalisation (Brinkman) method of Angot, Bruneau and Fabrie (1999), the
masked topography of PALM, and the drag-porosity buildings of Meso-NH
(Aumond, Masson and Lac 2013):

- The solid fraction of each model layer comes from the building height
  histogram and the base-state level heights above ground. A layer at
  least `obstacle_solid_fraction` full is solid. Every u, v or w face next
  to a solid cell is blocked, the C-grid rule.
- A blocked face's coupled momentum is relaxed toward zero at the rate
  `obstacle_relax_factor / dt`.
- Partly built cells get canopy form drag `Cd a_f |U|`. `a_f` is the
  cell's frontal area index spread over its building volume profile, and
  Cd is `obstacle_drag_coefficient` (Coceal and Belcher 2004).
- Open faces beside or above a wall get log-law wall stress
  `(kappa / ln(d / z0))^2 |U| / spacing` for each wall, with d half the
  spacing and z0 `obstacle_wall_z0`. This is the wall model WRF-IBM uses (Lundquist et al.
  2010, 2012; Bao, Chow and Lundquist 2018).

All three act as one rate `k = a/dt + b|U|` per face. Each RK stage
subtracts `k / (1 + k dt)` times the coupled momentum from the face's
tendency, after the stage's other slow tendencies. That bounded implicit
form is stable for any k. The acoustic steps carry it as part of the held
slow forcing, so no acoustic kernel changes. The geometry is static (from
`phb`), so a restart rebuilds the same coefficients. The checkpoint binds
the buildings product's bytes, so resuming against a changed product is
refused. One fused kernel
(`kernels/obstacle_drag.cu`, CUDA and Metal) works on a sparse list of the
faces that touch an obstacle. Off, or with no buildings, nothing is built
and nothing launches, and the run steps to the same bits as before (checked
in fast and strict numerics).

WRF-IBM's cut-cell reconstruction would follow sloped roofs more
closely. It needs terrain-following interpolation stencils on every
boundary point, which a staircase of blocked faces avoids. At a few metres
the staircase is what PALM and most urban LES use.

**Benchmarks** (`woof.verify.cases.obstacle_canyon` and `obstacle_cube`,
RTX A6000):

| case | measure | woof | reference |
|---|---|---|---|
| 2-D canyon, H/W = 1, 10 cells per H | vortex centre x/W, z/H | 0.55, 0.45 | about 0.5 and 0.5 to 0.6 (Brown et al. 2000; Li, Liu and Leung 2008) |
| | recirculation cells up the canyon | 1 | 1 |
| | floor wind / U(2H), roof wind / U(2H) | -0.09, +0.20 | reverse floor flow, forward roof shear |
| | wind inside the buildings / U(2H) | 1.7e-4 | 0 |
| 2-D canyon, H/W = 2 | recirculation cells up the canyon | 2 | 2 (Li, Liu and Leung 2008; Sini, Anquetin and Mestayer 1996) |
| | primary vortex centre z/H | 0.67 | upper canyon |
| | floor wind / U(2H) | +0.02 | forward, under the lower counter-rotating vortex |
| cube, 8 cells per H, periodic 12H x 6H | reattachment behind the cube / H | 1.70 | about 1.6 (Martinuzzi and Tropea 1993), 1.7 (Shah and Ferziger 1997) |
| | horseshoe separation ahead / H | 0.5 | about 1.0 |
| | wind inside the cube / U(2H) | 0.009 | 0 |

The benchmarks run without a surface layer, so the ground takes the LES
closure's prescribed drag (`isfflx = 0`, `tke_drag_coefficient`). They set
it to the walls' own log law (z0 = 1 cm at the first level). With a
free-slip floor instead, no boundary layer approaches the cube: the
horseshoe shrinks to 0.25 H and the wake reattaches at 2.4 H. A real case
runs a surface layer on the ground. Eight cells per H under-resolve the
horseshoe; Martinuzzi and Tropea's 1.0 H is a channel flow at
Re_H = 4e4.

### Walls closed to sub-grid diffusion (`obstacle_diffusion_opt = 1`)

The obstacles block momentum, so advection through a facade or roof stops
with its wind. The LES closure's down-gradient fluxes do not know the
walls, so by default theta, moisture, TKE and chem still diffuse between a
solid cell and the air beside, above or below it. `obstacle_diffusion_opt
= 1` (woof's own, default 0, per domain, with `obstacle_opt = 1` or `2`)
closes those faces: every sub-grid scalar flux through a face of a solid
cell is zero, horizontal and vertical.

```toml
[[domain]]
obstacle_opt = 1
obstacle_file = "buildings_d03.nc"
obstacle_diffusion_opt = 1
```

It acts on the PBL-off LES closure (`diff_opt = 2`, `km_opt = 2` or `3`,
`bl_pbl_physics = 0`), which other mixing refuses by name. The horizontal
operator writes every face flux before it takes their divergence; the
closed faces (a solid cell on either side) are zeroed in between. The
vertical operator (`kernels/obstacle_diffusion.cu`, which composes
`smag2d.cu`) takes a zero flux at every w face with a solid cell above or
below. Solid cells are those of `obstacle_solid_fraction`, the same cells
that block momentum. Every other face keeps the operator's own expression,
so cells away from the walls, and a domain with no solid cell, step to the
words of the option off. Not closed: the ground's surface fluxes, the
sixth-order filter (`diff_6th_opt`) and advection through the porous
faces' relaxed velocity.

**Checks** (`tests/test_obstacle_diffusion.py`, CUDA and Metal): with the
diffusivities held fixed, perturbing only the solid cells leaves every open
cell's tendency word unchanged (it changes every one beside a wall without
the closure); cells with no solid cell within two cells keep the unclosed
words; a domain with no solid cell steps the words of the option off. In
still air beside a building that starts 1 K warmer than the air (the
street canyon, 50 steps of 0.1 s), the open air gains 245 K kg of theta
without the closure and 223 K kg with it: the closure removes the
diffusion share (about 9 %); the rest is the dynamics' (the unbalanced
start's pressure adjustment and advection through the porous faces'
relaxed wind), which it does not touch.

### Heat from the obstacles (`obstacle_heat_opt = 1`)

By default the obstacles are momentum only. Setting
`obstacle_heat_opt = 1` (with `obstacle_opt = 1`) lets their surfaces
exchange sensible heat with the air:

```toml
[[domain]]
obstacle_opt = 1
obstacle_file = "buildings_d03.nc"
obstacle_heat_opt = 1
obstacle_wall_temperature = 300.0   # K, every resolved facade
obstacle_roof_temperature = 310.0   # K, every resolved roof
```

A heated surface is a face between a fluid cell and a solid cell beside it
(x-, x+, y-, y+: a facade) or below it (a roof). The ground, ceilings and
the porous sub-grid facades of partly built cells are not heated. Each
surface uses WRF BEP+BEM's flux law (`phys/module_sf_bep_bem.F`, the same
in v4.7.1 and v4.8.1):

- facades use `flux_wall`. The McAdams convective coefficient
  `hc = 5.678 (1.09 + 0.23 |U|/0.3048)` below 4.88 m/s (a power law
  above) is capped at `rho cp / dt`, and the flux is `hc (theta - theta_s)`;
- roofs use the sensible part of `flux_flat`: Louis (1979) stability
  functions over the roof's half-cell height with roughness
  `obstacle_wall_z0`.

The air cell's wind, density and potential temperature drive the flux, and
the surface temperature becomes a potential temperature with the cell's
Exner function. Each RK stage adds the surfaces' heat, times its area
(`dz dy` for an x facade, `dz dx` for a y facade, `dx dy` for a roof), to
that cell's coupled theta tendency, after advection. The column mass
cancels from that tendency, so whatever heat the surfaces give up the
cell's air gains. The surface temperatures are fixed for the run (v1):
there are no wall layers, indoor air, radiation or shading. That is the
heated-canyon setup of the LES literature and a bound for a real city.
There is no extra restart state. One kernel (`kernels/obstacle_heat.cu`,
CUDA and Metal, rounding to nearest with no contraction) runs one thread
per heated cell. Off, or with no buildings, nothing is built or launched,
and a run steps to the same bits as before (fast and strict numerics, and
with `GPUWM_WRF_EXACT=1`).

**Checks** (`tests/test_obstacle_heat.py`):

- Both flux laws match WRF's `flux_wall` and `flux_flat` word for word on
  800 samples, against gfortran on glibc 2.39
  (`tools/obstacle_heat_bep_oracle`), in fast and strict numerics.
- One launch matches a float64 host reference with map factors, and the
  heat closes cell by cell.
- Heat off, heat on with no buildings, and heat on with every surface at
  zero all step to the words of the run without heat.

The heated canyon (`obstacle_canyon.run(heat=...)`, H/W = 1, 10 minutes,
one wall held 10 K above the starting air, RTX A6000) gives:

| heated wall | wall flux (W m-2) | canyon warming (K) | heat budget (air / surfaces) | vortex strength psi / (U H) |
|---|---|---|---|---|
| none | | | | 0.041 |
| leeward (upstream) | 58 | 0.69 | 0.995 | 0.047 |
| windward (downstream) | 59 | 0.95 | 1.000 | 0.032 (0.015 when the start is moved by one last bit) |

At canyon wind speeds (0.2 to 1 m/s) the McAdams coefficient is 6 to
9 W m-2 K-1. Times a wall-air difference that falls below 10 K as the
canyon warms, that gives the measured flux. A heated leeward wall drives its buoyancy
up the vortex's rising branch and strengthens it. A heated windward wall
opposes the sinking branch and weakens it, and the near-floor flow turns
forward. Kim and Baik (1999, 2001) and Sini, Anquetin and Mestayer (1996)
report the same, also in 2-D.

This run is strictly 2-D: its four rows along the street start identical and
stay so. It is also still changing at 10 minutes. In 3-D
(`run(heat=..., rows=20, noise=0.05, minutes=30, average_minutes=20)`: 40 m
of street, a random start of 0.05 m/s) a heated windward wall no longer
weakens the vortex; the table under the hex dycore below has the numbers.

### Live surfaces: the facet energy balance (`obstacle_heat_opt = 2`)

`obstacle_heat_opt = 2` (woof's own, WRF route, per domain) gives every
heated surface of option 1 a live temperature. Each surface is a *facet*: a
skin node and a slab of four equal layers behind it (five nodes, the last
the inside surface).

```toml
[[domain]]
obstacle_opt = 1
obstacle_file = "buildings_d03.nc"
obstacle_heat_opt = 2
obstacle_wall_temperature = 293.0     # K, every facade's start
obstacle_roof_temperature = 293.0     # K, every roof's start
obstacle_indoor_temperature = 295.0   # K, the indoor air behind every facet
obstacle_wall_material = "brick"      # default concrete
obstacle_roof_material = "asphalt"    # default concrete
```

- **Materials** (`woof.core.obstacle_facets.MATERIALS`): concrete, brick,
  stone, asphalt and wood, each with a slab thickness, conductivity,
  volumetric heat capacity, albedo and emissivity (dry values from Oke 1987,
  *Boundary Layer Climates*).
- **Air side**: the Louis (1979) wall function. Roofs use BEP+BEM's
  `flux_flat` with its stability functions over half the cell height, as
  option 1 does. Facades use the same law, neutral (buoyancy acts along a
  wall, not across it), over half the wall-normal spacing, with the wind
  along the wall (v and w on an x facade, u and w on a y facade).
- **Inside**: the inside surface exchanges heat with the indoor air through
  ISO 6946's interior surface coefficients (1/0.13 W m-2 K-1 on walls,
  1/0.10 on roofs).
- **Conduction**: one backward-Euler step per model step, after the last RK
  stage, from that stage's air-side flux. That is the flux the air took
  over the whole step, so the heat the air gains is the heat the facets give
  up. Each slab stores exactly the heat its two surfaces take (the rows of
  its tridiagonal system telescope). The temperatures are float32 pairs,
  because one step's increment is often far below one float32 word of
  300 K.

**Shortwave.** At every radiation call each facet absorbs

`(1 - albedo) (DNI cos_i lit + SWDDIF F_sky + albedo_ground (SWDDIR + SWDDIF) F_ground)`

with the radiation driver's direct and diffuse split (SWDDIR, SWDDIF: the
Ruiz-Arias split for Dudhia and GSFC, which the option turns on, or the
scheme's own beam), `DNI = SWDDIR / cos(zenith)`, the ground albedo of
the facet's column, and the sun of WRF's solar geometry (declination and
hour angle, as the radiation driver computes COSZEN) at the facet's own
column, turned by the column's map rotation. `lit` is a ray marched towards
the sun over the solid mask (steps of a quarter of the smallest spacing):
the facet is lit when the ray climbs above the tallest building without
entering a solid cell. `F_sky` and `F_ground` are each facet's view factors
of the sky and the ground. They come from 512 equal-weight, cosine-weighted
rays (16 rings by 32 azimuths) marched once at attach; the rest of the
hemisphere is other walls. A periodic axis wraps rays. Beyond an open side
the ground is taken flat and bare. A run without a shortwave scheme gives
the facets no shortwave. A scheme that hands over sunlight but no split is
refused by name at the first period. The shortwave is recomputed from the
held fields and the call's time, so a resume needs no extra record.

**Longwave.** Every step each facet receives

`F_sky GLW + F_ground (eps_g sigma T_g^4 + (1 - eps_g) GLW)`

from the radiation driver's GLW and the land surface's TSK and EMISS at its
column, through the same view factors. It emits `eps sigma T_s^4` over the
same share `F_sky + F_ground` of its hemisphere. The walls it sees are taken
at its own temperature, so that exchange nets to zero. The emission is
linearised implicitly in the step. A run without a longwave scheme gives
the facets no longwave.

The facets are checkpointed as records keyed by face, `(global mass-cell
index) * 5 + slot` (slots x-, x+, y-, y+, roof), sorted by key, in the
`facets/` namespace. The key names a face of the whole domain, not a rank's
window, so records from any rank layout gather to the same bytes
(`obstacle_facets.gather`). A resume installs them by key and refuses
records of other faces.

**Split grids** (`[devices] count > 1` slabs, streamed `[tiles]`): each
window builds its facets with the domain's keys and marks the ones its
interior owns. Their rays cross the whole domain: the window takes the
domain's level heights from the domain geography (`setup/phb`, `setup/ht`)
once and the domain's solid mask from the buildings product, so a window's
facets see the shadows and sky the resident run's do. The sun is computed
per column. A halo facet steps beside its owner and only heats halo air,
which the exchange overwrites. A split checkpoint gathers the owned records
by key into the resident file's `facets/` members and header. A split
resume hands every window its faces, including the halo ones, from the same
records.

Exact mode refuses the option by name, because WRF has no resolved-building
energy balance to match; correct mode runs it. The hex mesh refuses it by
name (it takes options 0 and 1). Off, nothing is imported and runs are
unchanged. Two kernels (`kernels/obstacle_facets.cu`, CUDA and Metal,
rounding to nearest with no contraction) run one thread per heated cell and
one per facet.

**Checks** (`tests/test_obstacle_facets.py`, CUDA and Metal):

- Four layers with 100 W m-2 into a 0.3 m concrete slab, insulated inside:
  after 100 h the profile about its mean matches the analytic quasi-steady
  profile `(Q D / k)(1/3 - x/D + x^2 / 2D^2)` and the mean warms at
  `Q / (C D)`. Forty layers match the Fourier series of the transient at
  5.6 h.
- With every surface term on, each slab's change of heat content equals
  `dt (q_surf + q_inside)` to a relative 1e-4.
- The heated canyon (`obstacle_canyon.run_facets`, H/W = 1, the leeward
  wall's facets started 10 K above the air, one minute, RTX 3070): wall
  flux 52 W m-2 and skin cooling 0.04 K. The slabs' heat change matches
  their surface fluxes to 5e-8, and the air's theta gain matches the
  facets' heat to 0.988, as option 1's air side does.
- View factors: an isolated block's roof sees only sky (1 exactly), and its
  walls see sky 0.5 and ground 0.5 (exactly, by the up-down symmetric
  ray set). A 2-D canyon wall at height z (H = W = 20 m) sees the sky
  `0.5 (1 - a / sqrt(a^2 + W^2))` (a = H - z) and the floor
  `0.5 (1 - z / sqrt(z^2 + W^2))`, both to 0.013.
- Shadows: a 12 m cube in front of a 20 m block, under three suns (20-30
  degrees high, 0 and +-20-25 degrees off the axis). Every facet whose
  answer is clear by two ray steps (1,872 facet-suns) is lit exactly when
  the exact ray-box intersection says so. The absorbed shortwave matches the
  formula above.
- The driver's sun (Edinburgh, 21 June, 16:05 UTC) lights the south- and
  west-facing walls and not the others. It reads SWDDIR and SWDDIF once
  per radiation period.
- Longwave: an insulated brick slab with 350 W m-2 from a sky and ground
  that fill 0.6 of its hemisphere settles at `(L / (sigma 0.6))^(1/4)` =
  318.48 K, to 1e-5 K. Each facet's incoming longwave matches the formula
  above, prescribed and from the driver's fields.
- The canyon under sun and sky, with the shortwave and longwave above: the
  slabs' heat change matches their surface fluxes to 1e-4.
- Split equals one card (`tests/test_obstacle_facets_split.py`, under a
  prescribed sun and sky): two and four slabs in threads mode, two slabs in
  sequential mode, and four streamed tiles through one buffer. Every
  carrier word is the resident run's, and the windows' owned facet records
  gather to the resident records' bytes. A split checkpoint written half
  way and resumed on two slabs continues to the resident words.
- With no buildings the run steps to the words of the run without
  obstacles. A checkpoint continues to the words of the unbroken run, the
  facet records included, and records split over two column windows (each
  holding the other's edge column) gather to the one-rank bytes.

### On the hex (MPAS) dycore

`woof hex forecast` takes the same option on the WOOF-physics route and on
the MPAS suite route (the default):

```bash
woof hex forecast ... --obstacle-opt 1 --obstacle-file buildings_hex.nc
```

`--obstacle-solid-fraction`, `--obstacle-relax-factor`,
`--obstacle-drag-coefficient` and `--obstacle-wall-z0` take the same names
and defaults as above. The product is a `woof-buildings.v1` file made on the
mesh's own cells: `aggregate(rasters, VoronoiGrid.from_mesh(mesh))` in
`woof.static.buildings` gives shape `(1, nCells)`, and `woof buildings
--hex-mesh` makes it (next section).

A hex product records the identity of the mesh it was built on
(`mesh_identity` in its receipt: the sha256 of `nCells` and the cell centres
and areas rounded to float32, so the file's binary64 and a resident float32
mesh give the same digest; on a limited-area mesh, the cells without the
padded column). `woof hex forecast` reads it before the device upload, and
the attach step checks it again against the resident mesh: a product built
on another mesh, even one with the same number of cells, is refused by name.
A product with no recorded identity (made before products carried one, or
by hand) is accepted on its shape alone with a warning, and the run's
`obstacles-receipt.json` says `mesh_identity_verified: false`; rebuild it
through `VoronoiGrid` to get the check. Products of projected (WRF) grids
carry no mesh identity and are unaffected.

The method is the one above, moved onto the C-grid. The Voronoi edges carry
the normal momentum `rho_u` and the cells' w faces carry `rho_w`. An edge
is blocked when either of its two cells is solid in that layer, and a w face
when the layer above or below it is solid. Canopy drag uses the frontal
area index for flow along the edge normal. Wall stress counts each cell's
solid neighbours, weighted by wall length over cell area and by the angle
between wall and flow. Each RK stage of each dynamics substep subtracts
`k / (1 + k dt)` times the stage's momentum after its other slow
tendencies, with dt the substep, and the acoustic steps carry it as held
forcing. Two kernels (`woof/hex/obstacles.py`, CUDA and Metal) work on
sparse lists of the edges and w faces that touch an obstacle. Off, the
module is never imported and nothing launches; with `--obstacle-opt 1` and an
empty product, no obstacle kernel launches and the state stays unchanged. Either
way the run steps to the same bits as before (checked in child processes in fast,
strict and wrf_exact numerics, on CUDA and Metal).

Refused, by name: any obstacle flag without `--obstacle-opt 1`; opt 1
without a file or with a missing file; a product that is not `(1, nCells)`;
obstacle cells with spacing over 500 m; the
partitioned executor (`--samehost-devices`), `--hosts` and a moving region; local time stepping and partial nests (the obstacles
would never be applied); the RRFS fork dycore and the pre-v8.4.1 step loop.
A regional mesh keeps buildings out of its boundary rings.

On the MPAS suite route the obstacles attach to the same resident dycore
driver, so the momentum and heat terms run at the same points of its RK
stage. The suite's theta_m is moist, so the heat divides it by
`1 + Rv/Rd qv` with the suite's own qv row (`tests/test_hex_obstacles_suite_route.py`
replays the moist kernel word for word). A suite checkpoint's carrier
records the obstacle identity and a resume checks it as below; a native-file
restart (`config_do_restart`) with obstacles is refused, since the MPAS
restart stream cannot record which buildings the run had.

A hex checkpoint (`--checkpoint-hours`) written with obstacles attached
carries their identity: the five settings (eight with heat) and the sha256 of the product
file (not its path). `--restart-from` refuses by name, as `obstacle_opt`,
a run whose obstacles differ from the checkpoint's: obstacles on to off, off
to on, another product or another setting. The obstacles hold no state of
their own, so a restart with the same product continues word for word like
the unbroken run (tested on CUDA and Metal). A checkpoint of a run with no
obstacles has no such entry and is byte- and key-identical to before.

**Heat** (`--obstacle-heat-opt 1`, with `--obstacle-wall-temperature` and
`--obstacle-roof-temperature` in K) is `obstacle_heat_opt = 1` on the hex
mesh, with the same flux laws (BEP+BEM's `flux_wall` for facades and the
sensible part of `flux_flat` for roofs, the device functions the gfortran
oracle grades). A facade is the face across a Voronoi edge between a fluid
cell and a solid neighbour in the same layer, with area over volume
`dvEdge / areaCell`; a roof is a solid layer directly below a fluid cell,
`1 / dz`. The wind is the cell's speed in MPAS's kinetic-energy form
(`sum ke_weight u^2` over the cell's edges). The prognostic is MPAS's
coupled `rho_zz theta_m`, so each RK stage, after its dynamics and physics
tendencies, subtracts `(1 + Rv/Rd qv) sum(sf A/V) / (zz cp)` from `tend_rt`
in the heated cells, with dt the large step. One kernel
(`obstacle_heat_mesh` in `kernels/obstacle_heat.cu`) runs one thread per
heated cell. The heat settings join the checkpoint identity only when the
heat is on, so earlier checkpoints still restart. Heat flags without
`--obstacle-opt 1` are refused as never read. `obstacles-receipt.json`
gains a `heat` entry: heated cells, facade and roof faces and areas, the
temperatures.

**Checks** (`tests/test_hex_obstacle_heat.py`, CUDA and Metal): the
kernel's per-face fluxes equal the oracle-graded probe word for word; its
tendency equals a float32 replay; the heat the surfaces give up equals
the heat the air gains (rtol 1e-5). Heat off, heat on with an empty
product, and heat on with every surface at 0 K (none) step to the words of
the momentum-only run, in fast, strict and wrf_exact numerics. A solid
column gets one facade per neighbour per layer and one roof.

**Facets** (`--obstacle-heat-opt 2`, with `--obstacle-indoor-temperature`,
and optionally `--obstacle-wall-material` and `--obstacle-roof-material`)
is the facet energy balance above on the hex mesh. Every surface of option
1 becomes a facet with a skin and a four-layer slab (the WRF route's
`obstacle_facet_step`), keyed `(k nCells + c) nslot + slot`. The
temperatures option 1 holds are the slabs' start. The air side is the Louis
law: neutral on facades over half `dcEdge`, with the cell's
kinetic-energy wind, and `flux_flat` on roofs (`obstacle_facet_heat_mesh`,
the same tendency as `obstacle_heat_mesh`). The dycore calls the heat every
RK stage of each dynamics subcycle. After the subcycle's last stage the
slabs step over the subcycle's step, with that stage's flux, so the air
gains what the facets give up. Both routes (WOOF-physics and the MPAS
suite) carry the facet records in their checkpoints (`obstacle_facets`,
keyed by face) and restore them by key. A checkpoint with facets refuses a
run without them, and the reverse. Exact mode refuses the option by name.
On the WOOF-physics route the facets take the same shortwave and longwave
as the WRF route's (`woof.hex.facet_radiation`):

- Each facet gets a centre and a frame in the mesh's Cartesian frame, in
  metres from a reference point on the sphere, so float32 keeps
  millimetres. A facade sits at its edge's midpoint, facing from the solid
  cell to the fluid one; a roof sits at its cell's centre, facing up.
- A ray's column is the nearest cell centre, found by walking neighbours.
  Its height is taken above the sphere, as `num / (sqrt(R^2 + num) + R)`,
  exact at any radius.
- View factors use the same 512 rays and are computed at attach. The sun
  is WRF's solar geometry at each column, and SWDDIR, SWDDIF, ALBEDO, GLW,
  TSK and EMISS come from the physics seam's `PhysicsDriver`, which a
  `phase2_observers` hook hands over every step. The facets ask the driver
  for the Ruiz-Arias split.
- Checkpoints carry the shortwave held since the last radiation call
  (`q_sw`).
- The MPAS suite route's facets take no radiation: its radiation hands over
  no direct/diffuse split. The partitioned executor refuses
  `--obstacle-opt` as a whole.

**Checks** (`tests/test_hex_facet_radiation.py`, CUDA and Metal, on the
obstacle test sphere, R = 38 m):

- Every view-factor ray and every sun ray the kernel marches reaches what
  the same ray reaches when marched on the host in float64 with the exact
  nearest cell. Two columns and three suns give agreement 1.0.
- An isolated roof sees only sky.
- The absorbed shortwave and the incoming longwave follow their formulas,
  prescribed and from the seam driver's fields. The shortwave is held
  within a radiation call.
- Under sun and sky the slabs store what their surfaces take, to 7e-8.

The hex canyon (`woof.verify.cases.hex_obstacles.run_canyon(heat=...)`,
H/W = 1, 2.7 m cells, neutral) against the WRF route's, minutes 10 to 30.
Strength is the circulation, the wind's line integral around the street (up
the leeward wall, down the windward one) over U(2H) H:

| heated wall | WRF route, 2-D (4 identical rows) | WRF route, 3-D (20 rows), one value per start | hex, latitudes within 30° |
|---|---|---|---|
| none | 0.15 | 0.36, 0.30 | 0.15 |
| leeward (upstream), 10 K | | 0.51 | 0.53 |
| windward (downstream), 10 K | -0.03 | 0.42, 0.40 | 0.41 |
| windward (downstream), 40 K | -0.10 | 0.41 | 0.43, 0.42 (minutes 6 to 10; there 0.18 unheated and 0.26 at 10 K) |

A single value is a single run. Heat budgets close to
0.4% on the WRF route and 1e-6 on the hex one.

**Why the routes differ.** With the windward wall heated both routes first
lose the vortex: on the hex route it falls from 0.51 to 0.04 in five minutes.
There the 2-D WRF case stays. The hex street varies along its length, and
the vortex forms again (0.41 at ten minutes). So does the WRF route's once
it has 20 rows and a start that is not uniform along the street, with the
same heat code: on that route the number of dimensions alone turns the sign.
(The hex case cannot be run in 2-D.)
The heat is not the cause: both routes heat the right wall by the same flux
law and close the budget. In the first step (WRF cells of 2.5 m here) the
windward wall's air warms by 0.078 K/s on the WRF route and 0.073 on the hex
one. Per m2 of wall face the developed flux is the same, 64 W on both. In
the first step the hex one is the lower, 108 against 233.

**How far to trust it.** On the 3-D WRF route a heated windward wall does not
weaken the vortex; it strengthens it a little, by about as much as two
unheated starts differ. The 40 K run swings from 0.04 to 0.75 between
minutes. The hex route shows a larger gain mainly because its unheated vortex
is weaker, about half the 3-D WRF route's. That rests on one
hex run which is itself unsteady (0.10 to 0.22 by minute, 0.04 to 0.26 by
band of latitude), and its reason is not established.

Measurements show the opposite, a weaker vortex. The Froude number
Fr = U^2 / (g H dT / T) decides the regime; it is 3.8 here at 10 K and 0.95
at 40 K. In the wind tunnel of Kovar-Panskus et al. (2002,
doi:10.1023/A:1021345131117; H/W = 1, windward wall heated, Fr 0.27 to 2.03)
the reverse flow near the floor falls by up to 50% as Fr falls, and at Fr of
about 1 the vortex moves up and leaves slow air below it. Fellini et al.
(2020, arXiv:1812.00512) measured about 50% less wind in the canyon with the
windward wall heated and 37% more with the leeward wall, at Fr of about 0.8.
Cai (2008, EGU2008-A-04002) finds the windward case slowed in LES. So at
7 to 10 cells per building height neither route, run in 3-D, reproduces the
measured weakening, and the cause is unknown.
The 2-D run shows it, but loses it when the flow may vary along the street.
Do not use either to judge the ventilation of a street with a warm windward
wall. Finer cells and a longer street have not been tried.

**Changes to the hex case.** Earlier versions of this page gave 0.082 for the
heated windward wall against 0.045 unheated, from a street open along its
axis and an isothermal start. Air flowed in along that street and rose near
the equator (0.08 to 0.11 U at the roofs), and the strength was read from the
cross wind alone, which counts this inflow as vortex. `run_canyon` now starts
neutral, as the WRF case does, relaxes the wind along the street to zero over
1 s (`hold_axial`) and averages over |lat| < 30°. One row of cells at the
equator is not enough: heated, five bands of latitude range from 0.31 to 0.62.
`run_canyon(stratification="isothermal", hold_axial=False)` steps the old
case word for word.

The hex mesh's walls are zigzags, so the facades of a straight wall have
about 1.3 times its area (1.26 to 1.34 on the test meshes) and give off that
much more heat than the smooth wall would. Stairstep walls at an angle to
the WRF route's grid do the same.

**Benchmarks** (`woof.verify.cases.hex_obstacles`). There is no planar
periodic hex mesh, so the cases run on a small icosahedral sphere whose
equator is 12 H long (H = 20 m). The flow is a solid-body rotation held at
5 m/s above 2 H by a body force, with the planet's rotation set so that it
needs no pressure gradient. The dry v8.4.1 dycore runs with 2-D Smagorinsky
plus an explicit vertical Smagorinsky term, and the ground gets the walls'
log law.

| case | measure | CUDA (A6000) | Metal (Mac) | reference |
|---|---|---|---|---|
| cube, 1.3 m cells (15 per H) | reattachment / H | 1.80 | | about 1.6 to 1.7; WRF route 1.70 |
| | horseshoe separation / H | 0.36 | | WRF route 0.5 |
| | wind inside the cube / U(2H) | 0.002 | | 0 |
| cube, 2.7 m cells (7.5 per H) | reattachment / H | 2.12 | 2.18 | |
| | horseshoe separation / H | 0.05 | 0.05 | |
| | wind inside the cube / U(2H) | 0.003 | 0.003 | 0 |
| cube, variable mesh (2.1 m at the cube, coarser away) | reattachment / H, separation / H | 1.79, 0.33 | | |
| canyon H/W = 1, 2.7 m cells | recirculation cells up the canyon | 1 | | 1 |
| | vortex centre x/W, z/H | 0.55, 0.44 | | about 0.5 and 0.5 to 0.6; WRF route 0.55, 0.45 |
| | floor wind / U(2H), roof wind / U(2H) | -0.06, +0.08 | | WRF route -0.09, +0.20 |

The canyon is neutral with no wind along its street (see the changes
above), averaged over |lat| < 30° in minutes 6 to 10; Metal ran only the earlier, open and isothermal case. The
bars run almost pole to pole (|lat| < 88°): with an open street, bars that
stop at 60° let the air take the way round, a uniform back-flow of
-0.2 U(2H). CUDA and Metal agree on the cube to within the spread of a
turbulent wake (reattachment 2.12 and 2.18 H), not to the bit. The cube cases
still start isothermal.
With obstacles off, each reproduces its earlier runs bit for bit.

The test sphere (`graded_sphere_mesh` in the hex tests) ships zero
`weightsOnEdge` and unoriented `verticesOnEdge`, which removes the
vorticity flux, Coriolis and tangential wind. The case fills in Thuburn
weights and orients each edge as MPAS does. With both in place a balanced
solid body holds to 0.01 m/s.

#### Building the product for a hex mesh (`woof buildings --hex-mesh`)

```bash
woof buildings --hex-mesh grid.nc --hex-static static.nc \
    --overture --allow-odbl --output buildings_hex.nc
```

`--hex-mesh` takes the grid the forecast reads and `--hex-static` its
Earth-scaled static (as `woof hex` does; a unit-sphere grid alone is
refused, it carries no metres). The footprint pipeline is the one above:
`--overture`, `--footprints`, GEM-15 (`--no-gem15`), `--resolution`,
`--cache`, `--offline`. The cells it works on depend on the mesh:

- A limited-area mesh (`bdyMaskCell > 0` rings) builds over the
  `bdyMaskCell == 0` cells. The boundary rings, the cells beside them and the
  mesh's open edge are cleared in the product, which is the set the run keeps
  free of obstacles anyway; the receipt counts the cleared cells that held
  buildings. A run attaches the `(1, nCells)` product through its padded
  column, which never holds an obstacle.
- A global mesh needs `--bbox LON_MIN,LAT_MIN,LON_MAX,LAT_MAX`; only cells
  inside it get buildings.

Only the cells under the footprint box (the cells above plus two mean spacings)
take part in the aggregation, on a `VoronoiGrid` of that subset, so a big mesh
costs what its box costs. The box must not cross the antimeridian or reach
84 degrees latitude, and the usual lattice limit (150 million pixels) applies;
coarsen `--resolution` or shrink the box. The mesh identity of the whole mesh
goes into the product (see above).

A real-data smoke: a synthetic 50 m hex patch (limited-area, 7 boundary rings,
4921 cells) over midtown Manhattan with the Overture release of 2026-11-18
(4458 footprints, 64 dropped for want of a height) built in 64 s: 910 cells hold
buildings (mean plan fraction 0.54, tallest 443 m), none in the boundary
zone, and the 677 cells with buildings in the cleared rings and halo were
cleared.

## Terrain under buildings

Resolved buildings (and an urban canopy under LES) sit on top of the
terrain, so the terrain must be bare earth. Copernicus GLO-30, SRTM and the
GEM-15 `dsm` are surface models: over a city their heights include the
roofs, and the buildings would count twice.

A domain that sets `obstacle_opt > 0`, or runs `sf_urban_physics > 0`
(a `[shared]` key) with `km_opt` 2, 3 or 5, needs bare earth. For that
domain only:

- under the sub-km default (no `[static.highres]` block, GLO-30) or
  `terrain_source = "auto"`, it takes the bare-earth USGS 3DEP 1/3" DEM
  where the 3DEP envelope contains its footprint;
- outside 3DEP it is refused (`surface-model-under-buildings`); declare
  `terrain_source = "gem15-dtm"` (bare earth, experimental). Where GEM-15
  would fall back to GLO-30, that is refused too;
- a surface model you name yourself is kept, with one warning per domain.

The other domains of the tree, and configurations without buildings,
resolve exactly as before. The building domains are part of the static
identity (`bare_earth_domains`), so a preparation made without them is not
reused.

## A city check: Manhattan at 50 m and 25 m

This check asks whether individual buildings show up in a real-data LES, and
whether their heights in the model match the source data.

**Setup.**
- `woof domain` built a nested HRRR-route tree from 3 km down to 50 m:
  - 3 km, 1 km and 250 m parents, then a 50 m domain (370 x 320 cells,
    18.5 x 16 km) over Manhattan, Brooklyn and Queens;
  - a one-way 25 m nest (120 x 300 cells, 3 x 7.5 km) from the Battery to
    59th St;
  - 112 levels, about 5 m apart at the ground and 10 m apart at 100 m.
- Physics: the 250 m, 50 m and 25 m domains run LES (`km_opt = 3`, PBL off).
- Terrain: the bare-earth 3DEP 1/3" DEM (`[static.highres] terrain_source =
  "usgs-3dep-13as"`). On a city, use a bare-earth source. Copernicus
  GLO-30, the sub-km default, is a surface model with the buildings
  already in it. Since phase 2 a configuration with `obstacle_opt` (or an
  urban canopy under LES) does this itself; see "Terrain under buildings".
- Buildings: `woof buildings` made both products from an OpenStreetMap
  extract (256,305 footprints in the 50 m domain), with GEM-15 supplying
  missing heights. The 50 m product used a 12.5 m lattice, the default
  (dx/4) before #585's review fix capped it at 5 m. The 25 m product used
  a 5 m lattice.
- Run: HRRR initial and boundary data from 2026-11-02 19 UTC, wind about
  4 m/s from the SSW, on an RTX A6000 that other jobs were also using.
- Comparison: one run with buildings (`obstacle_opt = 1` on the 50 m and
  25 m domains) against one without. Fields are 10-minute output averaged
  over 19:20-20:00, so the first 20 minutes of spin-up are left out.

**Source heights.** GEM-15's median surface height over each footprint
(nDSM, surface minus terrain), compared with the OSM `height` tag (220,782
footprints):

| OSM height | footprints | GEM-15 minus OSM (bias) | RMSE | r |
|---|---|---|---|---|
| all | 220,782 | -3.1 m (-20%) | 8.5 m | 0.65 |
| 0-10 m | 133,563 | -1.5 m (-16%) | 2.9 m | 0.43 |
| 10-20 m | 72,963 | -3.2 m (-24%) | 4.9 m | 0.49 |
| 20-50 m | 11,718 | -10 m (-34%) | 12.7 m | 0.53 |
| 50-100 m | 2,138 | -35 m (-53%) | 39 m | 0.03 |
| 100-200 m | 348 | -107 m (-82%) | 112 m | -0.09 |
| 200-600 m | 52 | -253 m (-92%) | 263 m | 0.03 |

GEM-15 is good for low-rise buildings but loses towers. Its 15 m pixels
blend roofs with streets, and 21-26% of the pixels under towers over 100 m
are holes. Use it to fill missing heights under footprints, which is what
`woof buildings` does. GEM-15 on its own is a poor building map:

- it marks 85,714 cells built where OSM marks 48,656, because trees,
  bridges and highways pass its filters;
- its cell mean height has an 18.8 m RMSE against OSM.

OSM footprints with GEM-15 filling the gaps match the footprint-only
product to within +0.06 in plan area fraction and +0.7 m in mean height.

**Heights in the model.** The model's building height is the top of its
solid cells at each footprint centre, on the run's own levels. This
compares it with the OSM tag for footprints whose bounding box is at least
2,500 m2:

| domain | footprints | with a solid column | bias | median | RMSE | r |
|---|---|---|---|---|---|---|
| 50 m | 4,315 | 2,478 | -8.0 m | -2.3 m | 25 m | 0.86 |
| 25 m | 841 | 793 | -1.8 m | -1.0 m | 7.0 m | 0.99 |

At 25 m the model's buildings stand at their source heights, to within
about one level spacing. At 50 m, 43% of these footprints have no solid
column at their centre, and their volume is carried as canopy drag instead.

**Which buildings are resolved.** A building counts as resolved when at
least half its footprint lies in cells that are solid at 0-10 m. The table
covers the 25 m nest's interior, where the street grid is 18 m cross
streets, 30 m avenues and 60 m deep blocks:

| | 50 m | 25 m |
|---|---|---|
| buildings resolved | 59% (10,481 of 17,903) | 77% (13,805) |
| footprint area in solid cells | 64% | 76% |
| street area in fully open cells | 33% | 46% |
| street area in solid cells | 21% | 14% |
| resolved, under 250 m2 (11,171 buildings) | 54% | 72% |
| resolved, 250-1,000 m2 (5,205) | 65% | 84% |
| resolved, 1,000-2,500 m2 (1,180) | 70% | 93% |
| resolved, 2,500-10,000 m2 (326) | 86% | 97% |
| resolved, over 10,000 m2 (21) | 100% | 100% |

Over the whole 50 m domain, with its six-cell boundary ring left out:

- 10,524 ground columns are solid and 44,412 ground cells are porous;
- the tallest towers stay solid up to 390-400 m (8 columns);
- about a fifth of the buildings are resolved (28,682 of 150,780), which
  is a third of the footprint area. The domain includes the low-rise
  outer boroughs.

So 50 m resolves Manhattan's blocks and large buildings but not its
streets: a cross street narrower than a cell is closed or porous. 25 m
opens most avenues and many cross streets. That is the spacing to use when
the street canyons themselves matter.

**Wind.** Mean speeds over the built cells of the 25 m nest's area, taken
from the 50 m domain:

| height AGL | no buildings: mean (p10-p90) | buildings: mean (p10-p90) | w std, no buildings / buildings | max updraft, no buildings / buildings |
|---|---|---|---|---|
| 10 m | 4.2 (3.4-5.2) m/s | 0.5 (0.05-1.2) m/s | 0.05 / 0.06 m/s | 0.4 / 0.4 m/s |
| 30 m | 5.6 (4.8-6.4) m/s | 1.3 (0.2-2.7) m/s | 0.09 / 0.13 m/s | 0.4 / 0.9 m/s |
| 60 m | 7.0 (6.1-7.7) m/s | 2.9 (0.7-5.2) m/s | 0.17 / 0.23 m/s | 0.6 / 1.8 m/s |

With buildings, the wind follows the street grid:

- it channels along the open avenues and the waterfronts;
- it leaves slack wakes behind single towers that reach up to their heights;
- reversed flow appears in 2.5% of the open cells of the whole 50 m domain
  at 10 m (1.4% at 30 m, 0.4% at 60 m), and in none without buildings;
- up- and down-drafts sit on the tower edges: at 60 m they reach 1.8 m/s up
  and 1.9 m/s down, against 0.6 and 0.7 m/s without buildings.

On the cross-section along 42nd St, the solid towers stand at their
footprint heights, two of them about 185 and 215 m tall mid-section. Above
them the 25 m nest shows rotors and downwash that the 50 m domain smears
out.

In the 19:10 output, the lowest-level flow inside solid cells is 0.045 m/s
at 50 m and 0.023 m/s at 25 m. In open cells it is 2.5 and 1.7 m/s.

**Stations.** Model winds are given first and the station report second.
The Battery heliport (KJRB) at 19:56 UTC reported 4.1 m/s from 200°:

| run | 10 m wind |
|---|---|
| no buildings, 50 m | 4.4 m/s from 205° |
| buildings, 50 m | 3.5 m/s from 235° |
| buildings, 25 m | 3.4 m/s from 254° |

The model wind is taken from the nearest five cells with no building at
0-10 m, averaged over ±10 min. The station sits on the waterfront. The
buildings just inland veer the modelled wind from SSW to WSW, away from
the report.

2 m temperature is 3.0 K below the station's in both runs. The obstacles
exchange no heat (see Limitations). HRRR's 19 UTC start is already 4.8 K
below the station's 18:56 report.

The buildings run stopped at one model hour, so LaGuardia and Central Park
(20:51-20:53) are compared only without buildings:

- LaGuardia: 3.9 m/s from 200° against 4.6 m/s from 160°.
- Central Park: 4.6 m/s from 206° against 8.2 m/s from 240°. Its 2 m
  temperature runs on average 4.1 K below KJRB's in the archive at any time
  shift, so it is used for wind only.

**Cost.** Wall seconds per simulated hour for the whole 4- or 5-domain tree,
on a shared A6000:

| tree | wall s per simulated hour |
|---|---|
| 3 km to 50 m, no buildings | about 6,000 |
| with buildings and the 25 m nest, first 20 minutes | 11,500 (the GPU less busy) |
| with buildings and the 25 m nest, whole hour | 16,200 |

The 50 m domain takes most of the step. GPU memory was 17 GB without the
nest and 21 GB with it.

### Phase 2: two hours, Overture footprints

The same case was rerun with two changes:
- the run covers both model hours (19-21 UTC);
- the products come from `woof buildings --overture 2026-11-18.0` (now with `--allow-odbl`):
  - 50 m domain: 493,000 footprints;
  - 25 m nest: 26,165 footprints;
  - GEM-15 fills the missing heights.

The products use the 5 m lattice cap. The no-buildings run was repeated
over the same two hours. Outputs are 10-minute frames.

**Resolved buildings with Overture.** Same measure and area as above
(18,053 buildings in the 25 m nest's interior):

| | 50 m | 25 m |
|---|---|---|
| buildings resolved | 58% | 78% |
| footprint area in solid cells | 66% | 77% |
| street area in fully open cells | 27% | 44% |
| street area in solid cells | 21% | 15% |
| resolved, under 250 m2 | 52% | 72% |
| resolved, 1,000-2,500 m2 | 69% | 95% |

Overture's footprints are finer-grained than the OSM extract, so less
street is fully open (27% against 33% at 50 m, 44% against 46% at 25 m). The conclusion is unchanged: 25 m is
the spacing that opens the canyons.

**25 m against 50 m.** Mean wind over the 25 m nest's area. The 25 m
numbers come from the nest itself; the 50 m numbers come from the parent
over the same area. All cells are counted, open and built:

| window | height | 50 m: mean / p95 / w std | 25 m: mean / p95 / w std |
|---|---|---|---|
| 19:20-20:00 | 10 m | 0.98 / 3.6 / 0.06 m/s | 1.00 / 3.8 / 0.09 m/s |
| 19:20-20:00 | 30 m | 1.59 / 4.6 / 0.14 m/s | 1.62 / 4.9 / 0.21 m/s |
| 19:20-20:00 | 60 m | 2.93 / 6.1 / 0.23 m/s | 2.98 / 6.4 / 0.32 m/s |
| 20:00-21:00 | 10 m | 0.81 / 3.0 / 0.05 m/s | 0.84 / 3.1 / 0.08 m/s |
| 20:00-21:00 | 30 m | 1.29 / 3.8 / 0.11 m/s | 1.34 / 4.2 / 0.18 m/s |
| 20:00-21:00 | 60 m | 2.42 / 5.0 / 0.19 m/s | 2.52 / 5.4 / 0.27 m/s |

The mean wind is nearly the same at 25 m as at 50 m. The extra resolution
goes into the turbulence: vertical-velocity spread is 40-70% larger and
the gusts (p95) are 2-10% stronger.

Without buildings, the same built cells of the 50 m domain over
19:20-20:00 average 4.2, 5.6 and 7.0 m/s at 10, 30 and 60 m. That matches
phase 1. With buildings they average 0.5, 1.2 and 2.6 m/s.
Over 20:00-21:00 the wind weakens in both runs: 3.6, 4.8 and 6.2 m/s
without buildings, and 0.4, 1.0 and 2.1 m/s with them.

**Street canyons.** These are streamwise sections through the open cells
between two solid blocks, using the mean wind over each window. A canyon
holds a vortex when the flow in its lower half runs against the flow
above the roofs:

| window | domain | canyons | with a vortex | w up at the upwind wall |
|---|---|---|---|---|
| 19:20-20:00 | 50 m, no buildings | 222 | 0% | 50% |
| 19:20-20:00 | 50 m | 222 | 30% | 53% |
| 19:20-20:00 | 25 m | 1,700 | 43% | 64% |
| 20:00-21:00 | 50 m, no buildings | 234 | 0% | 51% |
| 20:00-21:00 | 50 m | 234 | 39% | 58% |
| 20:00-21:00 | 25 m | 1,771 | 45% | 64% |

At 25 m, the median canyon is 1.2 times as wide as its walls are tall,
against 2.5 at 50 m. Under WRF's skimming-flow regime, a canyon that narrow
should hold one vortex. 25 m finds a vortex in more canyons, and its
upwind-wall updraft is the textbook sense of rotation. 50 m catches only
the wider canyons.

**Tower wakes.** Speed deficit 200 m and 400 m downwind of five towers at
60 m, relative to the upwind wind at 60 m. Window 19:20-20:00:

| tower | no buildings, 50 m | buildings, 50 m | buildings, 25 m |
|---|---|---|---|
| One World Trade Center | 0.01 / 0.01 | 0.89 / 0.73 | 0.77 / 0.82 |
| Empire State | -0.04 / -0.04 | 0.89 / 0.62 | 0.84 / 0.45 |
| One Vanderbilt | 0.10 / 0.12 | 0.69 / 0.46 | 0.76 / 0.48 |
| Bank of America Tower | -0.01 / 0.01 | 0.90 / 0.84 | 0.82 / 0.85 |
| 30 Hudson Yards | 0.02 / 0.00 | 0.85 / 0.90 | 0.26 / 0.51 |

Most towers leave deficits of 0.45-0.9 out to 400 m; 30 Hudson Yards at
25 m is the exception (0.26 at 200 m). The neighbouring
blocks are in the same wake, though, so the deficit is the canopy's and
the tower's together, not the tower's alone. The Chrysler Building is
left out: in the product it is only 132 m tall at 50 m and 10 m at 25 m.
Both its footprint and GEM-15 miss the spire, and GEM-15 has a hole under
it.

**Stations.** Model winds against the reports. The model value is the
mean of the nearest five open cells over ±10 min:

| station, report | report | no buildings, 50 m | buildings, 50 m | buildings, 25 m |
|---|---|---|---|---|
| KJRB, 19:56 | 4.1 m/s from 200° | 4.4 from 205° | 3.0 from 243° | 3.1 from 262° |
| KJRB, 20:56 | 3.6 m/s from 220° | 3.7 from 211° | 2.5 from 247° | 2.6 from 268° |
| LaGuardia, 20:51 | 4.6 m/s from 160° | 3.9 from 200° | 2.5 from 218° | outside the nest |
| Central Park, 20:53 | 8.2 m/s from 240° | 4.6 from 206° | 1.7 from 212° | outside the nest |

The buildings make every station's wind weaker and veer it more westerly.
Without buildings, the 50 m domain is closer to the reports at all four.
The model's open cells near the stations are street and waterfront cells
below the roofs. The stations measure at the shore (KJRB), at an airfield
(LaGuardia) and above the park's canopy (Central Park). Both the
nearest-open-cell sample and the building heights are rough at this
spacing, so treat this as a sanity check, not a verdict.

2 m temperature agrees with and without buildings to within 0.3 K,
because the obstacles exchange no heat: about 3 K cold at KJRB, and 0.8 K (LaGuardia)
to 3.9 K (Central Park) warm.

**Metal against CUDA.** The first 10 minutes of the buildings run
(5-domain tree, to 19:10) were run on an Apple M3 Max (128 GB) as well as
on the A6000:

| | CUDA (shared A6000) | Metal (M3 Max) |
|---|---|---|
| integration time, 19:00-19:10 | 2,199 s | 5,252 s |
| 50 m, mean time per logged step | 0.30 s | 1.24 s |
| 25 m, mean time per logged step | 0.29 s | 0.41 s |
| peak memory | 21 GB (GPU) | 16.7 GB (resident) |

The runs are not bit-identical, and should not be expected to be:

- The initial states already differ in 21 of 179 float fields, by up to
  2e-4 in U and T. Preprocessing ran on different machines (the CUDA host
  and the Mac).
- At 19:10 the turbulence has decorrelated. The rms difference in U is
  0.27 m/s on the 50 m domain and 0.52 m/s on the 25 m domain, against
  field rms values of about 4.8 m/s.

At the time of the phase 2 run, `woof go` refused a forecast on Metal because
its readiness gate probed NVRTC; the workaround was `woof go --prepare-only`
then `woof sim --experiment-config <prepared>/experiment.toml --wps-namelist
<prepared>/namelist.wps <prepared>`. Since #909 the gate no longer refuses on
Metal: a buildings `woof go` (4-domain tree with `obstacle_opt = 1` on the 50 m
nest) passed the plan, fetch and root preparation on the Mac. The forecast
stage of that case has not yet been run end to end (see the PR).

**Cost, phase 2.** The two-hour buildings run with the 25 m nest took
34,800 s of integration on an A6000 that other jobs were also using. That
is about 17,400 s per simulated hour, in line with phase 1. The mean step
was 0.40 s on the 50 m domain and 0.38 s on the 25 m domain. Wall time
was 593 minutes for the two hours. The no-buildings rerun (4 domains, no
nest) took 241 minutes on the same GPU.

### URB_PARAM on a real city: table morphology against `urban_param_file`

This runs the `urban_param_file` ingest on real data. The question is
whether a `woof buildings` product feeds BEP and BEP+BEM and changes the
urban answer.

**Setup.**
- A two-domain tree from `woof domain --source hrrr-native`: a 3 km
  parent (58 x 60) and a 1 km nest (48 x 54, 48 x 54 km) over New York
  City and Newark. HRRR native levels from 2026-11-02 19 UTC, four hours,
  60 levels, the Thompson / YSU / Noah / RRTMGP profile.
- The product comes from `woof buildings` on the 1 km domain: Overture
  release 2026-11-18.0 and GEM-15 heights, 10 m lattice (the default 5 m
  lattice is over the 150 M pixel limit at 1 km). `URB_PARAM` has
  `HGT_URB2D` above zero in 2,032 of 2,592 cells; the largest cell mean
  height is 114 m and the largest plan fraction 0.61.
- Each run is the same tree with `sf_urban_physics` = 2 (BEP) or 3
  (BEP+BEM), once without a file (URBPARM table morphology) and once with
  `urban_param_file` on the 1 km domain (`urban_param_file = ".../bld_1km.nc"`).
- Source `hrrr` cannot run this: its certified raw namelist pins
  `sf_urban_physics = 0`, and `woof go` refuses with the reason and names
  `hrrr-native` / `hrrr-prs` as the sources that read the configuration
  themselves.

**What the file bound.** Each run prints a `[urban_param]` line (and so
into its `launch.log`) with the columns that kept the file and the ones
that did not:

```
{"grid_id": null, "option": 3, "sha256": "df5142...", "urban_columns": 1663,
 "kept": 1655, "zeroed_urban": 8, "dropped_nonurban": 377,
 "frc_urb2d_from_file": false, "lp_kept_mean": 0.1746,
 "lb_kept_mean": 0.479, "hgt_kept_mean": 8.97}
```

Of the 1,663 urban (MODIS class 13) cells, 1,655 keep the file's
morphology; 8 have `HGT_URB2D = 0` and run on the table (urban_var_init's
rule); 377 cells carry buildings in a non-urban land-use category, and their
morphology is dropped, as in WRF. The product has no `FRC_URB2D`, so the
route's urban fraction stays.

**Difference from the table, kept urban cells, hourly means of 15 minute
frames (file minus table, 19-23 UTC, so 14:00-18:00 local, sunset at about
21:30 UTC):**

| field | BEP | BEP+BEM |
|---|---|---|
| T2 | -0.02, -0.08, -0.20, -0.49, -0.47 K | 0.00, -0.05, -0.20, -0.52, -0.57 K |
| TSK | +0.34, +0.18, -0.10, -0.52, -0.65 K | +0.44, +0.25, -0.27, -0.86, -1.06 K |
| UST | -0.05, -0.07, -0.03, +0.01, +0.01 m/s | -0.08, -0.10, -0.06, -0.02, -0.02 m/s |
| HFX | +2.2, -4.2, -4.4, -1.0, -1.1 W/m2 | +4.6, -3.7, -4.4, -0.1, -0.3 W/m2 |
| 10 m wind | +0.58, +0.74, +0.50, +0.47, +0.44 m/s | +0.59, +0.72, +0.35, +0.30, +0.28 m/s |

Over the whole four hours the urban-cell mean 10 m wind goes from 1.95 to
2.52 m/s (BEP) and from 1.16 to 1.64 m/s (BEP+BEM); T2 from 291.57 to
291.36 K and from 291.75 to 291.54 K. The largest single-cell T2 change is
2.1 K (BEP) and 1.8 K (BEP+BEM). Non-urban cells move by 0.1 m/s in wind
and 0.03 K or less in T2 (through the shared surface and boundary layer).
The cause (the kept cells' mean height is 9 m and mean plan fraction 0.17) was not isolated further here.

**Stations** (`source.coop` `bkr/obs`, nearest cell, hourly METAR within
the four hours; only three stations in the domain reported in the window,
so these are 1, 1 and 4 reports, a sanity check and not a skill score):

| station | reports | T2 bias table / file (BEP) | wind bias table / file (BEP) |
|---|---|---|---|
| 72503 (LaGuardia) | 1 | +1.23 / +1.12 K | -2.09 / -1.90 m/s |
| 72506 | 1 | +4.25 / +4.20 K | -5.51 / -6.66 m/s |
| KJRB (Manhattan heliport) | 4 | -1.80 / -1.87 K | -0.59 / -0.49 m/s |

BEP+BEM moves the three stations' T2 by the same size, within 0.1 K, and
their wind by 0.1 to 0.8 m/s. The file changes the 1 km urban answer by
a few tenths of a kelvin and a few tenths of a metre per second, well
below the model's bias against these reports, so it does not show a score
gain at this resolution, only that morphology drives the urban fluxes in
the expected direction.

**Single-layer UCM (option 1).** With the table (`urban_param_file`
unset) the SLUCM run completes once the first model level is high enough
(a lowest layer 50 m deep, `woof domain --dzbot 50`; the default
60-level ladder is refused at plan time with the remedy). With the file it
stops at step 1: the file's `MH_URB2D` reaches 114 m in the Manhattan core,
and the NUDAPT arm's `ZDC + Z0C + 2 m` then exceeds the first model level,
which WRF stops on in `module_sf_urban.F:825`. The run reports that WRF
check by name. Use option 2 or 3 where the product has tall buildings,
or give option 1 a product whose heights stay below the first level.

## Licences

Licences were checked on the publishers' own pages on 31 December 2026. Every
source in the default chain can be read without registration.

| source | licence | default | attribution woof records |
|---|---|---|---|
| Scottish Public Sector LiDAR DSM/DTM | OGL-UK-3.0 (the publisher's AWS registry entry: all data OGL v3 except the phase 2 LAZ point clouds, which woof does not read) | yes | "Contains public sector information licensed under the Open Government Licence v3.0: Scottish Public Sector LiDAR, Crown copyright Scottish Government and partners" |
| EA LIDAR Composite DSM/DTM 1 m | OGL-UK-3.0 | yes | "© Environment Agency copyright and/or database right 2022" |
| GEM-15 v1 nDSM | CC-BY-4.0 | yes | "This dataset is produced by Google." with the Batchu et al. (2026) citation |
| GHSL GHS-BUILT-H / GHS-BUILT-S R2023A | CC-BY-4.0 | yes | "GHSL, European Commission Joint Research Centre" with the Pesaresi and Politis (2023) citations |
| 3DBAG | CC-BY-4.0 | `--heights 3dbag` | "© 3DBAG by tudelft3d and 3DGI" |
| Google Open Buildings | CC-BY-4.0 (dual-licensed; woof takes CC BY) | user file | "Google Open Buildings" |
| your own DSM/DTM (`--ndsm`, e.g. USGS 3DEP, public domain) | as supplied | user files | "as supplied by the user" |
| Overture Maps buildings | ODbL-1.0 | `--allow-odbl` only | "© OpenStreetMap contributors, Overture Maps Foundation" |
| Microsoft GlobalMLBuildingFootprints | ODbL-1.0 | `--allow-odbl` only | "Microsoft GlobalMLBuildingFootprints" |
| OpenStreetMap | ODbL-1.0 | `--allow-odbl` only | "© OpenStreetMap contributors" |

woof redistributes none of this data. A model input you derive from ODbL
footprints is a Produced Work and must carry the attribution. A derived
database you share publicly must itself be under ODbL. The product's
`attribution` attribute and its receipt (`odbl_attribution`) carry the lines.

## Limitations
- Resolved obstacles (`obstacle_opt = 1`) act on momentum only unless
  `obstacle_heat_opt = 1` adds heat from fixed-temperature surfaces. Scalars are
  not masked: advection through a blocked face stops with its wind, but
  sub-grid diffusion across a wall does not unless `obstacle_diffusion_opt
  = 1` closes it (LES closure only). `obstacle_opt = 2` keeps chem rows out
  of the solid cells (see [CONFIGURATION.md](CONFIGURATION.md)). Buildings exchange no
  moisture. Their surface temperatures are prescribed, with no wall layers,
  indoor air, radiation or shading.
- Buildings in the specified or nested boundary ring of a domain, or
  within two cells of an open edge, are dropped, so the boundary update
  and the obstacles never fight. A periodic axis keeps every cell.
- A moving frame (`umove`, `vmove`) is refused: the buildings are fixed
  to the ground.

- Building heats, shading and moisture are not represented. The product
  describes geometry only.
- With pixels assigned by centre, a cell smaller than about three source
  pixels gets the source's blockiness. GEM-15 at 15 m cannot resolve a 10 m
  street.
- Rotation from the source's UTM grid onto the model axes is taken once,
  at the raster centre.
