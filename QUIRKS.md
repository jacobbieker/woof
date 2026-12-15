# Quirks of the reference models

Behaviour of a reference model (WRF, MPAS, E3SM, WRFDA, mpas_tools) that WOOF
keeps or corrects, and where. docs/public/FORK.md has the corrections that are
on by default.

## X1: hex atmosphere + MPAS-Ocean

- **MPAS-Ocean v8.4.2, `config_sw_absorption_type = 'none'`** (the Registry default) with bulk
  forcing drops the absorbed shortwave from the ocean entirely: it goes only to
  `penetrativeTemperatureFlux`, which 'none' never applies. The coupled mode sets 'jerlov', as E3SM
  does.
- **MPAS-Ocean v8.4.2, Jerlov shortwave below a shallow column's bottom** (`pen*w[maxLevelCell]`)
  leaves the ocean. The X1 books show it as `heat_below_bottom_j` (in H1, about 1% of the window's
  heat change). No correction; it is what v8.4.2 does.
- **MPAS-Ocean v8.4.2, `smooth_topography` with a cell that has no ocean neighbour** sets
  `maxLevelCell = 1` (its `maxLevel` starts at 0), and the monotone advection then refuses the column.
  The X1 cull never keeps such a cell, and the build refuses one by name.
- **mpas_tools 2.2.2 `MpasCellCuller.x`** (kept by the port, no correction option: the culler is a
  mesh tool and the port's output is defined as the culler's):
  1. `edgesOnEdge`: `cell1 == cellMap.at(cell1)` and `cell2 == cellMap.at(cell1)` are comparisons
     (no-ops), where `=` was meant. An edge with one culled cell keeps its full old stencil (culled
     edges as 0, weights kept, `nEdgesOnEdge` = the old length) instead of getting an empty one; only
     input boundary edges get `nEdgesOnEdge = 0`. MPAS-Ocean's init and forward re-derive what they
     need, so this is harmless downstream, but it is what the files hold.
  2. `cellsOnCell` slots `j >= nEdgesOnCell` hold the mapped `edgesOnCell` words (buffer reuse).
  3. `areaTriangle` is re-summed from the kept kites for every vertex (0.0 + k0 + k1 + k2). It can
     differ in the last bits from the input's `areaTriangle` even where no cell was culled.
  4. The string attributes `history`, `parent_id` and `mesh_spec` carry a trailing NUL (`get_str`
     reads len+1).
  5. Only `cullCell == 1` culls (2 does not); `areaCell < 0` culls.
  6. A culled cell with more sides than any kept cell makes `nEdgesOnEdge > maxEdges2`: a C++ heap
     overrun into the next row, overwritten later (for the last edge, past the buffer).
- **E3SM v3.2.0 `seq_diag_mct`** (all as E3SM has them; none is a physical error in the budgets, so
  there is no corrected option and no exact-mode split):
  1. There is no salt budget. `Fioi_salt` is looked up in x2o and i2x and never used. The X1 salt
     check is WOOF's own.
  2. The `do_o2x`, `do_x2o`, `do_xao`, `do_a2x`, `do_x2a`, `do_i2x` and `do_x2i` arguments are
     presence flags: a present `.false.` still adds the bundle.
  3. Each routine looks its bundles' fields up on its first call only (`first_time`) and keeps the
     positions. The exception is the sea ice's i2x, which is looked up on every call. A bundle absent
     on the first call is read at position 0, outside the vector; the port refuses that by name.
  4. `seq_diag_atm_mct` requires `lfrin` in `fractions_a` even when the grids are the same and it
     uses `lfrac`. `samegrid_al` is fixed on the first call.
  5. x2o must carry `PFioi_bergh` and `PFioi_bergw` (iceberg fields). MCT stops otherwise, even in a
     configuration without icebergs.
  6. `hlatfus` and `hiroff` are set to -latice times the running snow and frozen-runoff sums after
     each loop, not accumulated per call.
  7. With no xao bundle, x2o's turbulent fluxes count as the ocean's receive (`o2c_ocn`).
  8. A print before any accumulation divides by `budg_ns` = 0, so the tables print NaN and Infinity.
  9. `max(0.0_r8, x)` drops NaN (gfortran's MAX gives 0).
  10. Hemispheres split on `lat > 0`: lat 0 and -0 count as south, and so does NaN.
- **E3SM `ocn_init_mct`** moves the ocean clock to the coupling alarm at the start, so the ocean's
  stamps run one window ahead of the driver's. The X1 books stamp the driver's time.
- **r8 conservation is measured against the content.** The ocean state is r8 and a one-hour window's
  heat change is about 1e-6 of the column content, so the ocean's own r8 rounding alone exceeds 1e-12
  of the change (H1: median 4.8e-12, max 5.2e-10; 7.5e-18 of the content). The X1 gate accepts 1e-12
  of the change or 1e-15 of the content, and keeps both numbers.
- **MPAS-Ocean r8 on a sphere, glibc libm.** <!-- X1-LIBM -->
