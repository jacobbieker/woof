# MPAS-Ocean v8.4.2 land-ice fluxes and effective density oracle

Written by `tools/mpas_ocean_oracle/build.sh` and
`make_fixture.py --piece land_ice` on pb (Linux 6.12 x86_64, glibc 2.44),
2026-11-20; the three HollandJenkins and advection-diffusion cases added
2026-12-11 (every earlier case regenerates byte for byte).

- MPAS source: github.com/MPAS-Dev/MPAS-Model tag v8.4.2, commit
  `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified. build.sh checks
  `tools/mpas_ocean_oracle/SOURCES.sha256`.
- `mpas_ocn_surface_land_ice_fluxes.F`, `mpas_ocn_effective_density_in_land_ice.F`
  and `mpas_ocn_equation_of_state.F` (its `ocn_freezing_temperature`, the
  land-ice cavity coefficients) are compiled verbatim.
- Compiler: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0 (`mpas-oracle` pixi
  environment), `-O0 -ffp-contract=off`, `-DSINGLE_PRECISION` for
  `oracle-r4.npz`, RKIND 8 for `oracle-r8.npz`; no FMA instruction in any
  object; `sqrt` compiles to the IEEE square-root instruction. libm: the
  host glibc 2.44.
- Driver: `run_land_ice.F90` (stream: `oracle_stream.F90`). It calls
  `ocn_surface_land_ice_fluxes_init`, `ocn_surface_land_ice_fluxes_build_arrays`
  with the stream's dt, `ocn_surface_land_ice_fluxes_thick` on
  `surfaceThicknessFlux`, `ocn_surface_land_ice_fluxes_vel` on `surfaceStress`
  and `surfaceStressMagnitude`, `ocn_surface_land_ice_fluxes_tracers` on
  `activeTracersSurfaceFlux`, then `ocn_effective_density_in_land_ice_update`,
  and writes every field back.

## Cases

| case | nCells (solved) | what it covers |
|---|---|---|
| `standalone_isomip` | 40 (40) | 'standalone', ISOMIP |
| `standalone_jenkins` | 44 (44) | 'standalone', Jenkins; 3 tracers; the 0.001 interface-salinity floor |
| `standalone_jenkins_halo_configured` | 48 (31) | Jenkins with every coefficient configured, swapped var_array indices, a 1e6 Pa cavity reference pressure, 17 halo cells |
| `standalone_isomip_halo_configured` | 36 (25) | ISOMIP configured, swapped indices, 11 halo cells |
| `coupled` | 42 (42) | 'coupled': the coupler's fluxes kept, the effective density updated |
| `pressure_only` | 30 (30) | 'pressure_only': nothing written |
| `standalone_hollandjenkins` | 46 (46) | 'standalone', HollandJenkins melt (the Jenkins interface solve on its transfer velocities) |
| `standalone_jenkins_advdiff` | 50 (50) | Jenkins with `config_land_ice_flux_useHollandJenkinsAdvDiff`: `compute_HJ99_melt_fluxes`, the freeze solution where the melt is negative |
| `standalone_hollandjenkins_advdiff_halo_configured` | 44 (30) | HollandJenkins with the advection-diffusion fluxes, every coefficient configured, swapped indices, 14 halo cells |

Three-fifths of the cells lie under land ice (fraction at least 0.5); an
eighth of the boundary layers are fresh (salinity from -0.5 to 5e-4), so the
Jenkins interface salinity reaches its floor. The neighbour lists hold a
tenth missing cells and the cell mask a fifth of zeros. The fields the
routines write start from noise. The advection-diffusion cases draw the
boundary layer's salinity positive and `landIceSurfaceTemperature` from -30
to -2 C.

v8.4.2 cannot run `config_land_ice_flux_useHollandJenkinsAdvDiff`:
`ocn_surface_land_ice_fluxes_build_arrays` looks up
`freezeFreshwaterFluxScratch`, `freezeHeatFluxScratch` and
`freezeIceHeatFluxScratch`, the Registry declares
`freezeThicknessFluxScratch`, `freezeTemperatureFluxScratch` and
`freezeIceTemperatureFluxScratch`, and `mpas_allocate_scratch_field`
dereferences the null pool lookup. The oracle's stream supplies the scratch
fields under the names the code reads, so the routine runs verbatim; the
port runs the option only with `woof_land_ice_hj99_advdiff = 'run'`.

## Grading

`tests/test_mpas_ocean_land_ice_parity.py` and `woof hex ocean verify` run
`woof.hex.mpas_ocean.land_ice_v842`, and every word must be bit-identical.

## Quirks kept, and their corrected opt-ins

v8.4.2's ISOMIP branch of `ocn_surface_land_ice_fluxes_build_arrays` calls
`ocn_freezing_temperature` with `salinity =
landIceBoundaryLayerTracers(indexBLT, iCell)`, the boundary layer's
temperature where its salinity belongs. The fixture holds that, and the
default keeps it word for word. The corrected form,
`woof_land_ice_isomip_freezing_salinity = 'boundary_layer_salinity'` (not an
MPAS config, so not in the stream), takes `indexBLS`; it is checked on its own
against a numpy reference and physical bounds in
`tests/test_mpas_ocean_quirk_opt_ins.py`, not against this fixture.

HollandJenkins's transfer velocity (in the diagnostics oracle) leaves out the
friction velocity; `woof_land_ice_hj_transfer_velocity = 'friction_velocity'`
puts it back and is checked the same way.
