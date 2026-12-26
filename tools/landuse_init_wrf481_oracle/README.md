# WRF 4.8.1 landuse_init

`build.sh WRF_SOURCE OUT` compiles WRF 4.8.1's own `landuse_init` (unedited, cut from
`phys/module_physics_init.F`) with `landuse_init_driver.F90` and writes its MAVAIL and THC words.
`words.txt` holds them, one line per column: fractional_seaice, day of year, latitude, column, land
category, MAVAIL, THC. The columns are the 20 MODIS categories, a snow-covered grassland and two
sea-ice cells (ice fraction 0.6 and 0.03) on water. `tests/test_hex_surface_inputs.py` compares
hex's values with them.
