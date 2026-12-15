# MpasCellCuller.x oracle (mpas_tools 2.2.2) for woof.hex.mpas_ocean.cull_v842

Written by `MpasCellCuller.x` of conda-forge `mpas_tools 2.2.2` (build
`py314hfa6ad5e_0`; the netCDF-C culler,
`mesh_tools/mesh_conversion_tools_netcdf_c/mpas_cell_culler.cpp`, which the
conda recipe installs, not the legacy netcdf-cxx one in
`mesh_conversion_tools/`), run in a `mesh` pixi env on a Linux CUDA host (Linux x86-64,
libnetcdf 4.x, `NC_NETCDF4` output) on 2026-12-15 by
`tools/mpas_ocean_cull/make_cull_oracle.py oracle CASE` as
`MpasCellCuller.x mesh.nc culled_mesh.nc [mask args] -c`.

Each `CASE/words.json` holds: the output's data model, dims (in order;
`Time` unlimited = 0), every variable (in order: dims, dtype, shape, the
sha256 of its little-endian words, its attributes) and the global attributes
(every character, read with netCDF-C's `nc_get_att_text`: the culler carries a
NUL into `history`, `parent_id` and `mesh_spec`; `file_id` is random per run
and not recorded), the sha256 of `culled_graph.info`, `cellMapForward.txt` and
`cellMapBackward.txt`, and the sha256 of the inputs (`mesh.nc`, mask files).

| case | input | cull mask | input committed |
|---|---|---|---|
| `planar` | mpas_tools `make_planar_hex_mesh(nx=10, ny=12, dc=10 km, nonperiodic_x=True)` + `convert` | synthetic: a "continent", a kept island cell with every neighbour culled, a culled lake cell with every neighbour kept, a `cullCell = 2` cell (kept: the culler tests `== 1`), a cell with negative `areaCell` (culled) | yes |
| `planar_masks` | the same mesh, no `cullCell`, `|areaCell|` | `-i mask_invert.nc` (2 regions + 1 transect) then `-p mask_preserve.nc` (`cellSeedMask`) | yes |
| `qu240` | QU240: `build_spherical_mesh` (jigsaw), 240 km everywhere, 1-degree width grid, Earth radius 6371 km | `cull_v842.ocean_cull_cell`: landmask == 0 in the connected main ocean; each QU240 cell's landmask is the hex x1.40962 static's at the nearest x1.40962 cell centre | no: `~/.cache/woof/mpas_ocean_cull/cases/qu240/mesh.nc` (sha256 in words.json; source mesh sha256 in case.json) |
| `x1.40962` | the hex atmosphere's 120 km grid `x1.40962.grid.nc` (sha256 `9a9e1909...12bb9`, the Ian 2022 case's, components/hex/examples/coupled-ocean-ian-2022.json) | `cull_v842.ocean_cull_cell` on the hex static's (`x1.40962.native.static.nc`) landmask: 29317 ocean cells of 40962 | no: `~/.cache/woof/mpas_ocean_cull/cases/x1.40962/mesh.nc` |

`mesh.nc` of each case is the culler's input variables of the source mesh
(their stored dtypes and dims) plus `cullCell` (int32), 64-bit-offset netCDF.

Regenerate (the `mesh` env on a Linux CUDA host, at `<scratch>/mesh-env`, `pixi run -e mesh`;
woof env for `inputs`):

```sh
python tools/mpas_ocean_cull/make_cull_oracle.py planar OUT          # mesh env
python tools/mpas_ocean_cull/make_cull_oracle.py qu240 OUT/qu240src  # mesh env (jigsaw)
python tools/mpas_ocean_cull/make_cull_oracle.py inputs OUT --grid x1.40962.grid.nc \
    --static x1.40962.native.static.nc --qu240 OUT/qu240src/base_mesh.nc    # woof env
python tools/mpas_ocean_cull/make_cull_oracle.py oracle OUT/<case>   # mesh env, each case
```

jigsaw's QU240 is not guaranteed bit-reproducible across hosts or versions:
the gate pins the input by sha256, so a regenerated QU240 needs its
words.json regenerated with it. The spherical cases' tests skip when the
input is absent (`$WOOF_MPAS_OCEAN_CULL_CASES`, default
`~/.cache/woof/mpas_ocean_cull/cases`).

Licences: mpas_tools is BSD-3 (LANL); the planar meshes and masks are
synthetic; the x1.40962 grid is MPAS-Atmosphere's public mesh; the landmask
comes from woof's own hex static for that grid. Nothing here is flight or observational data.
