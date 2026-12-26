"""Cases and the stream layout for the MPAS-Ocean init-mode oracle.

``tools/mpas_ocean_oracle/run_init.F90`` drives MPAS-Model v8.4.2's init mode
(``src/core_ocean/mode_init``, compiled verbatim) with gfortran -O0
-ffp-contract=off at RKIND 4 and 8, on one block. A case's
``oracle_init_piece`` picks what it drives:

- ``shared``: every vertical grid generator, ``ocn_alter_bottomDepth_for_pbcs``
  and ``ocn_compute_layerThickness_zMid_from_bottomDepth`` per column, the five
  cell markers, and the forward mode's maximum mesh density with
  ``ocn_init_routines_compute_mesh_scaling``;
- ``case``: ``ocn_init_mode_run``'s case setup for ``config_init_configuration``;
- ``rx1``: ``ocn_init_vertical_grid_with_max_rx1`` (the Haney-number
  constrained grid under land ice) on a mesh with real connectivity
  (:func:`woof.verify.mpas_ocean_hexmesh.hex_mesh`), rough bathymetry and a land
  ice shelf;
- ``haney``: ``ocn_compute_Haney_number`` on the same kind of mesh.

The planar meshes have halo cells and edges beyond ``nCellsSolve`` and
``nEdgesSolve`` (the halo edges shortest, so a minimum taken over the halo
shows), and every output field starts from noise, so a word the routine does
not write is checked too. The stream is :mod:`woof.verify.mpas_ocean_stream`'s.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from woof.hex.mpas_ocean.init_v842 import DEFAULT_CONFIGS as _INIT_DEFAULTS
from woof.hex.mpas_ocean.eos_v842 import DEFAULT_CONFIGS as _EOS_DEFAULTS
from woof.verify import mpas_ocean_stream as _stream
from woof.verify.mpas_ocean_hexmesh import hex_mesh as _hex_mesh
from woof.verify import mpas_ocean_tend_oracle as _tend
from woof.verify.measure_common import measure_report
from woof.verify.mpas_ocean_tend_oracle import PRECISIONS

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_init"
CASES_PER_PRECISION = True
REAL, INT, DIM, DIMS, SCRATCH = _stream.REAL, _stream.INT, _stream.DIM, _stream.DIMS, _stream.SCRATCH
#: the fixed-size vertical grids and their interface counts
FIXED_GRIDS = {"60layerPHC": 61, "42layerWOCE": 43, "100layerACMEv1": 101}

SHARED_FIELDS = (
    ("mesh", "nCells", DIM, ()), ("mesh", "nEdges", DIM, ()), ("mesh", "nVertLevels", DIM, ()),
    ("mesh", "xCell", REAL, ("C1",)), ("mesh", "yCell", REAL, ("C1",)),
    ("mesh", "refBottomDepth", REAL, ("L",)), ("mesh", "bottomDepth", REAL, ("C1",)),
    ("mesh", "maxLevelCell", INT, ("C1",)), ("mesh", "cullCell", INT, ("C1",)),
    ("mesh", "pbcBottomDepth", REAL, ("C1",)), ("mesh", "pbcMaxLevelCell", INT, ("C1",)),
    ("mesh", "pbcErr", INT, ("C1",)), ("mesh", "zErr", INT, ("C1",)),
    ("mesh", "meshDensity", REAL, ("C1",)), ("mesh", "cellsOnEdge", INT, (2, "E1")),
    ("mesh", "meshScalingDel2", REAL, ("E1",)), ("mesh", "meshScalingDel4", REAL, ("E1",)),
    ("mesh", "meshScaling", REAL, ("E1",)),
    ("state", "ssh", REAL, ("C1",)),
    ("verticalMesh", "interfaceLocations_uniform", REAL, ("LP1",)),
    ("verticalMesh", "interfaceLocations_1dCVTgenerator", REAL, ("LP1",)),
    *(("verticalMesh", f"interfaceLocations_{g}", REAL, (n,)) for g, n in FIXED_GRIDS.items()),
    *(("diagnostics", name, REAL, ("L", "C1"))
      for name in ("ltBare", "zMidBare", "ltRest", "zMidRest", "restRest", "ltSsh", "zMidSsh", "restSsh")),
)

#: the rx1 and haney pieces' fields (mpas_ocn_init_vertical_grids.F:636-1076)
RX1_FIELDS = (
    ("mesh", "nCells", DIM, ()), ("mesh", "nEdges", DIM, ()), ("mesh", "nVertLevels", DIM, ()),
    ("mesh", "maxEdges", DIM, ()),
    ("mesh", "nEdgesOnCell", INT, ("C1",)), ("mesh", "cellsOnCell", INT, ("ME", "C1")),
    ("mesh", "edgesOnCell", INT, ("ME", "C1")), ("mesh", "cellsOnEdge", INT, (2, "E1")),
    ("mesh", "maxLevelCell", INT, ("C1",)), ("mesh", "cullCell", INT, ("C1",)),
    ("mesh", "bottomDepth", REAL, ("C1",)), ("mesh", "refBottomDepth", REAL, ("L",)),
    ("verticalMesh", "refLayerThickness", REAL, ("L",)), ("verticalMesh", "restingThickness", REAL, ("L", "C1")),
    ("state", "ssh", REAL, ("C1",)), ("state", "layerThickness", REAL, ("L", "C1")),
    ("forcing", "landIceFraction", REAL, ("C1",)),
    ("diagnostics", "zMid", REAL, ("L", "C1")), ("diagnostics", "verticalStretch", REAL, ("L", "C1")),
    ("diagnostics", "rx1InitSmoothingMask", INT, ("C1",)),
    ("diagnostics", "rx1Edge", REAL, ("L", "E1")), ("diagnostics", "rx1Cell", REAL, ("L", "C1")),
    ("diagnostics", "rx1MaxEdge", REAL, ("E1",)), ("diagnostics", "rx1MaxCell", REAL, ("C1",)),
    ("diagnostics", "globalRx1Max", REAL, ()), ("diagnostics", "globalVerticalStretchMax", REAL, ()),
    ("diagnostics", "globalVerticalStretchMin", REAL, ()),
    ("scratch", "zInterfaceScratch", SCRATCH, ("LP1", "C1")), ("scratch", "goalStretchScratch", SCRATCH, ("L", "C1")),
    ("scratch", "goalWeightScratch", SCRATCH, ("L", "C1")), ("scratch", "zTopScratch", SCRATCH, ("C1",)),
    ("scratch", "zBotScratch", SCRATCH, ("C1",)), ("scratch", "zBotNewScratch", SCRATCH, ("C1",)),
    ("scratch", "smoothingMaskNewScratch", INT, ("C1",)),
)
#: Registry defaults (v8.4.2, Registry.xml) of the rx1 configs
RX1_CONFIG = {"config_density0": 1026.0, "config_alter_ICs_for_pbcs": False,
              "config_pbc_alteration_type": "full_cell", "config_min_pbc_fraction": 0.10,
              **{name: value for name, value in _INIT_DEFAULTS.items() if name.startswith("config_rx1_")}}

#: debugTracers' group size (index_tracer1 is its first tracer)
N_DEBUG = 2
#: the isomip_plus piece: ocn_init_setup_isomip_plus on a hexagonal mesh, its
#: topography file the stream's 'topography' pool (Fortran (x, y) extents NX, NY)
ISOMIP_FIELDS = (
    ("mesh", "nCells", DIM, ()), ("mesh", "nEdges", DIM, ()), ("mesh", "nVertices", DIM, ()),
    ("mesh", "nVertLevels", DIM, ()), ("mesh", "maxEdges", DIM, ()),
    ("mesh", "nEdgesOnCell", INT, ("C1",)), ("mesh", "cellsOnCell", INT, ("ME", "C1")),
    ("mesh", "edgesOnCell", INT, ("ME", "C1")), ("mesh", "cellsOnEdge", INT, (2, "E1")),
    ("mesh", "xCell", REAL, ("C1",)), ("mesh", "yCell", REAL, ("C1",)),
    ("mesh", "refBottomDepth", REAL, ("L",)), ("mesh", "bottomDepth", REAL, ("C1",)),
    ("mesh", "bottomDepthObserved", REAL, ("C1",)), ("mesh", "oceanFracObserved", REAL, ("C1",)),
    ("mesh", "maxLevelCell", INT, ("C1",)), ("mesh", "cullCell", INT, ("C1",)),
    ("mesh", "fCell", REAL, ("C1",)), ("mesh", "fEdge", REAL, ("E1",)), ("mesh", "fVertex", REAL, ("V1",)),
    ("state", "ssh", REAL, ("C1",)), ("state", "layerThickness", REAL, ("L", "C1")),
    ("state", "effectiveDensityInLandIce", REAL, ("C1",)),
    ("tracers", "index_temperature", DIM, ()), ("tracers", "index_salinity", DIM, ()),
    ("tracers", "index_tracer1", DIM, ()),
    ("tracers", "activeTracers", REAL, ("T", "L", "C1")),
    ("tracers", "debugTracers", REAL, (N_DEBUG, "L", "C1")),
    ("verticalMesh", "refLayerThickness", REAL, ("L",)), ("verticalMesh", "refZMid", REAL, ("L",)),
    ("verticalMesh", "restingThickness", REAL, ("L", "C1")),
    ("diagnostics", "zMid", REAL, ("L", "C1")), ("diagnostics", "density", REAL, ("L", "C1")),
    ("diagnostics", "modifySSHMask", INT, ("C1",)), ("diagnostics", "tracersSurfaceValue", REAL, ("T", "C1")),
    ("diagnostics", "verticalStretch", REAL, ("L", "C1")),
    ("diagnostics", "rx1InitSmoothingMask", INT, ("C1",)),
    ("diagnostics", "rx1Edge", REAL, ("L", "E1")), ("diagnostics", "rx1Cell", REAL, ("L", "C1")),
    ("diagnostics", "rx1MaxEdge", REAL, ("E1",)), ("diagnostics", "rx1MaxCell", REAL, ("C1",)),
    ("diagnostics", "globalRx1Max", REAL, ()), ("diagnostics", "globalVerticalStretchMax", REAL, ()),
    ("diagnostics", "globalVerticalStretchMin", REAL, ()),
    ("forcing", "landIceFraction", REAL, ("C1",)), ("forcing", "landIcePressure", REAL, ("C1",)),
    ("forcing", "landIceDraft", REAL, ("C1",)), ("forcing", "evaporationFlux", REAL, ("C1",)),
    ("forcing", "seaIceSalinityFlux", REAL, ("C1",)), ("forcing", "seaIceHeatFlux", REAL, ("C1",)),
    ("tracersInteriorRestoringFields", "activeTracersInteriorRestoringValue", REAL, ("T", "L", "C1")),
    ("tracersInteriorRestoringFields", "activeTracersInteriorRestoringRate", REAL, ("T", "L", "C1")),
    ("scratch", "zInterfaceScratch", SCRATCH, ("LP1", "C1")), ("scratch", "goalStretchScratch", SCRATCH, ("L", "C1")),
    ("scratch", "goalWeightScratch", SCRATCH, ("L", "C1")), ("scratch", "zTopScratch", SCRATCH, ("C1",)),
    ("scratch", "zBotScratch", SCRATCH, ("C1",)), ("scratch", "zBotNewScratch", SCRATCH, ("C1",)),
    ("scratch", "smoothingMaskNewScratch", INT, ("C1",)), ("scratch", "scratchZMid", SCRATCH, ("L", "C1")),
    ("scratch", "scratchMaxLevelCell", INT, ("C1",)),
    ("topography", "x", REAL, ("NX",)), ("topography", "y", REAL, ("NY",)),
    ("topography", "Z_bed", REAL, ("NX", "NY")), ("topography", "Z_ice_draft", REAL, ("NX", "NY")),
    ("topography", "landFraction", REAL, ("NX", "NY")), ("topography", "floatingIceFraction", REAL, ("NX", "NY")),
    ("topography", "smoothedDraftMask", REAL, ("NX", "NY")),
)
CASE_FIELDS = (
    ("mesh", "nCells", DIM, ()), ("mesh", "nEdges", DIM, ()), ("mesh", "nVertices", DIM, ()),
    ("mesh", "nVertLevels", DIM, ()), ("mesh", "nVertLevelsP1", DIM, ()),
    ("mesh", "nCellsSolve", DIM, ()), ("mesh", "nEdgesSolve", DIM, ()),
    ("mesh", "xCell", REAL, ("C1",)), ("mesh", "yCell", REAL, ("C1",)), ("mesh", "dcEdge", REAL, ("E1",)),
    ("mesh", "refBottomDepth", REAL, ("L",)), ("mesh", "refBottomDepthTopOfCell", REAL, ("LP1",)),
    ("mesh", "vertCoordMovementWeights", REAL, ("L",)), ("mesh", "bottomDepth", REAL, ("C1",)),
    ("mesh", "maxLevelCell", INT, ("C1",)), ("mesh", "cullCell", INT, ("C1",)),
    ("mesh", "fCell", REAL, ("C1",)), ("mesh", "fEdge", REAL, ("E1",)), ("mesh", "fVertex", REAL, ("V1",)),
    ("state", "layerThickness", REAL, ("L", "C1")),
    ("tracers", "index_temperature", DIM, ()), ("tracers", "index_salinity", DIM, ()),
    ("tracers", "index_tracer1", DIM, ()),
    ("tracers", "activeTracers", REAL, ("T", "L", "C1")),
    ("tracers", "debugTracers", REAL, (N_DEBUG, "L", "C1")),
    ("verticalMesh", "refZMid", REAL, ("L",)), ("verticalMesh", "restingThickness", REAL, ("L", "C1")),
    # internal_waves, sea_mount, soma, ziso
    ("mesh", "nVerticesSolve", DIM, ()),
    ("mesh", "latCell", REAL, ("C1",)), ("mesh", "lonCell", REAL, ("C1",)), ("mesh", "latEdge", REAL, ("E1",)),
    ("mesh", "latVertex", REAL, ("V1",)), ("mesh", "yEdge", REAL, ("E1",)), ("mesh", "yVertex", REAL, ("V1",)),
    ("mesh", "xEdge", REAL, ("E1",)), ("mesh", "xVertex", REAL, ("V1",)),
    ("verticalMesh", "refLayerThickness", REAL, ("L",)),
    ("forcing", "windStressZonal", REAL, ("C1",)), ("forcing", "windStressMeridional", REAL, ("C1",)),
    ("tracersSurfaceRestoringFields", "activeTracersSurfaceRestoringValue", REAL, ("T", "C1")),
    ("tracersSurfaceRestoringFields", "activeTracersPistonVelocity", REAL, ("T", "C1")),
    ("tracersInteriorRestoringFields", "activeTracersInteriorRestoringValue", REAL, ("T", "L", "C1")),
    ("tracersInteriorRestoringFields", "activeTracersInteriorRestoringRate", REAL, ("T", "L", "C1")),
)

#: Registry defaults (v8.4.2, mode_init/Registry*.xml) of the init configs the drivers read
BASE_CONFIG = {
    "config_density0": 1026.0, "config_vertical_grid": "uniform", "config_1dCVTgenerator_stretch1": 1.0770,
    "config_1dCVTgenerator_stretch2": 1.0275, "config_1dCVTgenerator_dzSeed": 1.2,
    "config_alter_ICs_for_pbcs": False, "config_pbc_alteration_type": "full_cell", "config_min_pbc_fraction": 0.10,
    "config_hmix_scaleWithMesh": False, "config_maxMeshDensity": -1.0,
    "config_baroclinic_channel_use_distances": False, "config_baroclinic_channel_surface_temperature": 13.1,
    "config_baroclinic_channel_bottom_temperature": 10.1,
    "config_baroclinic_channel_temperature_difference": 1.2,
    "config_baroclinic_channel_gradient_width_frac": 0.08, "config_baroclinic_channel_gradient_width_dist": 40e3,
    "config_baroclinic_channel_bottom_depth": 1000.0, "config_baroclinic_channel_salinity": 35.0,
    "config_baroclinic_channel_coriolis_parameter": -1.2e-4,
    "config_lock_exchange_bottom_depth": 20.0, "config_lock_exchange_cold_temperature": 5.0,
    "config_lock_exchange_warm_temperature": 30.0, "config_lock_exchange_direction": "y",
    "config_lock_exchange_salinity": 35.0, "config_lock_exchange_layer_type": "z-level",
    "config_lock_exchange_isopycnal_min_thickness": 0.01,
    "config_overflow_use_distances": False, "config_overflow_bottom_depth": 2000.0,
    "config_overflow_ridge_depth": 500.0, "config_overflow_plug_temperature": 10.0,
    "config_overflow_domain_temperature": 20.0, "config_overflow_salinity": 35.0,
    "config_overflow_plug_width_frac": 0.10, "config_overflow_slope_center_frac": 0.20,
    "config_overflow_slope_width_frac": 0.05, "config_overflow_plug_width_dist": 20e3,
    "config_overflow_slope_center_dist": 40e3, "config_overflow_slope_width_dist": 7e3,
    "config_overflow_layer_type": "z-level", "config_overflow_isopycnal_min_thickness": 0.01,
}
# internal_waves, sea_mount, soma and ziso: their Registry defaults, as the port records them
BASE_CONFIG.update({name: value for name, value in _INIT_DEFAULTS.items()
                    if name.startswith(("config_internal_waves_", "config_sea_mount_", "config_soma_", "config_ziso_"))
                    or name in ("config_write_cull_cell_mask", "config_use_debugTracers", "config_eos_linear_alpha")})
# ziso reads config_ziso_restoring_temp_ts, which no Registry declares, and never uses it
BASE_CONFIG["config_ziso_restoring_temp_ts"] = 0.0
#: the ZISO cases' channel, scaled to the test meshes (about 220 km north to south)
_ZISO = {"mesh:y_period": 2.2e5, "config_ziso_meridional_extent": 2.2e5, "config_ziso_restoring_sponge_l": 2.0e4,
         "config_ziso_wind_transition_position": 1.2e5, "config_ziso_antarctic_shelf_front_width": 6.0e4,
         "config_ziso_slope_center_position": 1.0e5, "config_ziso_slope_half_width": 3.0e4}
#: the spherical (soma) cases' radius
_SPHERE = {"mesh:on_a_sphere": True, "mesh:sphere_radius": 6.371e6}

#: the isomip_plus cases' configs: the Registry defaults (v8.4.2, Registry.xml,
#: mode_init/Registry_isomip_plus.xml) and the equation of state's
ISOMIP_CONFIG = {
    **RX1_CONFIG, **_EOS_DEFAULTS, "mesh:on_a_sphere": False,
    "config_init_configuration": "isomip_plus", "config_land_ice_flux_mode": "standalone",
    "config_vert_levels": -1, "config_iterative_init_variable": "landIcePressure",
    "config_use_rx1_constraint": False,
    **{name: value for name, value in _INIT_DEFAULTS.items() if name.startswith("config_isomip_plus_")},
}
#: Ocean0's equation of state (compass ocean/isomip_plus, template_init.xml)
_OCEAN0_EOS = {"config_eos_type": "linear", "config_eos_linear_alpha": 0.03836, "config_eos_linear_beta": 0.8059,
               "config_eos_linear_Tref": -1.0, "config_eos_linear_Sref": 34.2,
               "config_eos_linear_densityref": 1027.51}
#: the isomip_plus cases' fields that are not allocated (their package off)
ISOMIP_ABSENT = {
    "isomip_plus_coupled_partial_cell": (
        ("tracers", "debugTracers"), ("forcing", "seaIceHeatFlux"),
        ("tracersInteriorRestoringFields", "activeTracersInteriorRestoringValue"),
        ("tracersInteriorRestoringFields", "activeTracersInteriorRestoringRate")),
    "isomip_plus_ssh_full_cell_jm": (("state", "effectiveDensityInLandIce"),),
}

#: (name, seed, piece, (nx, ny) cells, nVertLevels, halo cells, debug tracers present, overrides)
CASES = (
    ("shared_partial_cell", 20263001, "shared", (8, 6), 12, 0, False, {
        "config_alter_ICs_for_pbcs": True, "config_pbc_alteration_type": "partial_cell",
        "config_hmix_scaleWithMesh": True}),
    ("shared_full_cell_given_density", 20263002, "shared", (7, 6), 9, 0, False, {
        "config_alter_ICs_for_pbcs": True, "config_pbc_alteration_type": "full_cell",
        "config_hmix_scaleWithMesh": True, "config_maxMeshDensity": 3.5, "mesh:on_a_sphere": True}),
    ("shared_unaltered_cvt", 20263003, "shared", (6, 5), 17, 0, False, {
        "config_1dCVTgenerator_stretch1": 1.05, "config_1dCVTgenerator_stretch2": 1.11,
        "config_1dCVTgenerator_dzSeed": 0.7, "config_min_pbc_fraction": 0.3}),
    ("shared_partial_cell_coarse", 20263004, "shared", (6, 6), 5, 0, False, {
        "config_alter_ICs_for_pbcs": True, "config_pbc_alteration_type": "partial_cell",
        "config_min_pbc_fraction": 0.45}),
    ("baroclinic_channel", 20263101, "case", (10, 12), 20, 14, True, {
        "config_init_configuration": "baroclinic_channel"}),
    ("baroclinic_channel_distances_60layer", 20263102, "case", (6, 10), 60, 8, False, {
        "config_init_configuration": "baroclinic_channel", "config_vertical_grid": "60layerPHC",
        "config_baroclinic_channel_use_distances": True, "config_baroclinic_channel_gradient_width_dist": 12e3,
        "config_baroclinic_channel_bottom_depth": 1500.0, "config_baroclinic_channel_coriolis_parameter": 1.0e-4}),
    ("lock_exchange_y", 20263201, "case", (6, 12), 20, 10, True, {"config_init_configuration": "lock_exchange"}),
    ("lock_exchange_x_42layer", 20263202, "case", (12, 6), 42, 8, False, {
        "config_init_configuration": "lock_exchange", "config_lock_exchange_direction": "x",
        "config_vertical_grid": "42layerWOCE"}),
    ("lock_exchange_z_odd", 20263203, "case", (6, 7), 9, 6, True, {
        "config_init_configuration": "lock_exchange", "config_lock_exchange_direction": "z"}),
    ("lock_exchange_isopycnal", 20263204, "case", (6, 12), 2, 6, True, {
        "config_init_configuration": "lock_exchange", "config_lock_exchange_layer_type": "isopycnal",
        "config_lock_exchange_isopycnal_min_thickness": 0.05}),
    ("overflow_z_level", 20263301, "case", (4, 24), 30, 8, True, {"config_init_configuration": "overflow"}),
    ("overflow_sigma_distances", 20263302, "case", (4, 20), 12, 8, False, {
        "config_init_configuration": "overflow", "config_overflow_layer_type": "sigma",
        "config_overflow_use_distances": True, "config_overflow_plug_width_dist": 6e3,
        "config_overflow_slope_center_dist": 14e3, "config_overflow_slope_width_dist": 3e3}),
    ("overflow_isopycnal", 20263303, "case", (4, 20), 2, 6, True, {
        "config_init_configuration": "overflow", "config_overflow_layer_type": "isopycnal"}),
    ("overflow_z_level_100layer", 20263304, "case", (3, 16), 100, 4, False, {
        "config_init_configuration": "overflow", "config_vertical_grid": "100layerACMEv1",
        "config_overflow_ridge_depth": 3500.0, "config_overflow_bottom_depth": 5900.0}),
    ("internal_waves_z_level", 20263401, "case", (6, 14), 20, 8, True, {
        "config_init_configuration": "internal_waves"}),
    ("internal_waves_isopycnal_distances", 20263402, "case", (5, 14), 12, 6, False, {
        "config_init_configuration": "internal_waves", "config_internal_waves_layer_type": "isopycnal",
        "config_internal_waves_use_distances": True, "config_internal_waves_amplitude_width_dist": 30e3}),
    ("sea_mount_sigma_exponential", 20263501, "case", (12, 12), 10, 10, False, {
        "config_init_configuration": "sea_mount"}),
    ("sea_mount_z_level_linear", 20263502, "case", (11, 12), 16, 8, True, {
        "config_init_configuration": "sea_mount", "config_sea_mount_layer_type": "z-level",
        "config_sea_mount_stratification_type": "linear"}),
    ("soma_100layer", 20263601, "case", (10, 12), 100, 10, True, {
        **_SPHERE, "config_init_configuration": "soma", "config_vertical_grid": "100layerACMEv1"}),
    ("soma_restoring_wrapped", 20263602, "case", (9, 10), 30, 8, False, {
        **_SPHERE, "config_init_configuration": "soma", "config_soma_vert_levels": 30,
        "config_soma_shelf_depth": 200.0, "config_soma_center_longitude": 359.0,
        "config_soma_use_surface_temp_restoring": True, "config_soma_domain_width": 1.0e6}),
    ("ziso_flat", 20263701, "case", (6, 26), 30, 8, False, {
        **_ZISO, "config_init_configuration": "ziso", "config_ziso_vert_levels": 30}),
    ("ziso_slope_asf_frazil_debug", 20263702, "case", (6, 26), 40, 8, True, {
        **_ZISO, "config_init_configuration": "ziso", "config_ziso_vert_levels": 40,
        "config_ziso_use_slopping_bathymetry": True, "config_ziso_add_easterly_wind_stress_ASF": True,
        "config_ziso_frazil_enable": True, "config_use_debugTracers": True}),
    ("ziso_no_cull_mask", 20263703, "case", (5, 24), 12, 6, False, {
        **_ZISO, "config_init_configuration": "ziso", "config_ziso_vert_levels": 12,
        "config_write_cull_cell_mask": False, "config_ziso_add_easterly_wind_stress_ASF": True}),
    # rx1 and haney: (nq, nr) hexagons on a torus; halo and debug unused
    ("rx1_partial_cell", 20263801, "rx1", (9, 8), 14, 0, False, {
        "config_alter_ICs_for_pbcs": True, "config_pbc_alteration_type": "partial_cell",
        "config_rx1_outer_iter_count": 6, "config_rx1_inner_iter_count": 5,
        "config_rx1_horiz_smooth_open_ocean_cells": 2}),
    ("rx1_full_cell_tight", 20263802, "rx1", (8, 8), 10, 0, False, {
        "config_alter_ICs_for_pbcs": True, "config_pbc_alteration_type": "full_cell",
        "config_rx1_max": 1.5, "config_rx1_outer_iter_count": 4, "config_rx1_inner_iter_count": 4,
        "config_rx1_min_levels": 1, "config_rx1_horiz_smooth_open_ocean_cells": 1,
        "config_rx1_min_layer_thickness": 5.0, "config_rx1_slope_weight": 0.3}),
    ("rx1_single_iterations_unaltered", 20263803, "rx1", (7, 9), 12, 0, False, {
        "config_rx1_outer_iter_count": 1, "config_rx1_inner_iter_count": 1, "config_rx1_max": 2.0,
        "config_rx1_horiz_smooth_open_ocean_cells": 0, "config_rx1_min_levels": 2,
        "config_rx1_horiz_smooth_weight": 0.5, "config_rx1_vert_smooth_weight": 2.0,
        "config_rx1_zstar_weight": 0.25}),
    ("rx1_defaults", 20263804, "rx1", (8, 7), 16, 0, False, {}),
    ("haney", 20263901, "haney", (9, 8), 14, 0, False, {}),
    ("haney_shallow", 20263902, "haney", (7, 7), 6, 0, False, {}),
    # isomip_plus on a synthetic geometry (_isomip_topography; not the ISOMIP+ file)
    ("isomip_plus_ocean0", 20264001, "isomip_plus", (14, 6), 12, 0, True, {
        **_OCEAN0_EOS, "config_iterative_init_variable": "landIcePressure_from_top_density",
        "config_use_rx1_constraint": True, "config_isomip_plus_init_bot_temp": 1.0,
        "config_isomip_plus_init_bot_sal": 34.7, "config_isomip_plus_restore_xMin": 30.0e3,
        "config_isomip_plus_restore_xMax": 36.0e3}),
    ("isomip_plus_coupled_partial_cell", 20264002, "isomip_plus", (12, 6), 10, 0, False, {
        "config_iterative_init_variable": "landIcePressure_from_top_density", "config_vert_levels": 10,
        "config_alter_ICs_for_pbcs": True, "config_pbc_alteration_type": "partial_cell",
        "config_min_pbc_fraction": 0.25, "config_land_ice_flux_mode": "coupled",
        "config_isomip_plus_effective_density": 1028.5, "config_isomip_plus_restore_xMin": 26.0e3,
        "config_isomip_plus_restore_xMax": 34.0e3}),
    ("isomip_plus_ssh_full_cell_jm", 20264003, "isomip_plus", (12, 7), 14, 0, True, {
        "config_eos_type": "jm", "config_iterative_init_variable": "ssh",
        "config_alter_ICs_for_pbcs": True, "config_pbc_alteration_type": "full_cell",
        "config_isomip_plus_minimum_levels": 1, "config_isomip_plus_min_column_thickness": 25.0,
        "config_isomip_plus_min_ocean_fraction": 0.3, "config_isomip_plus_max_bottom_depth": -600.0,
        "config_isomip_plus_restore_xMin": 24.0e3, "config_isomip_plus_restore_xMax": 30.0e3}),
    ("isomip_plus_pressure_rx1", 20264004, "isomip_plus", (13, 6), 9, 0, True, {
        "config_iterative_init_variable": "landIcePressure", "config_use_rx1_constraint": True,
        "config_rx1_max": 3.0, "config_rx1_outer_iter_count": 6, "config_rx1_inner_iter_count": 4,
        "config_isomip_plus_minimum_levels": 4, "config_isomip_plus_restore_xMin": 20.0e3,
        "config_isomip_plus_restore_xMax": 28.0e3, "config_isomip_plus_coriolis_parameter": -1.3e-4,
        "config_isomip_plus_restore_rate": 7.5, "config_isomip_plus_restore_evap_rate": 150.0}),
    ("isomip_plus_pressure_no_rx1", 20264005, "isomip_plus", (12, 7), 11, 0, False, {
        "config_iterative_init_variable": "landIcePressure", "config_use_rx1_constraint": False,
        "config_alter_ICs_for_pbcs": True, "config_pbc_alteration_type": "partial_cell",
        "config_min_pbc_fraction": 0.3, "config_isomip_plus_minimum_levels": 2,
        "config_isomip_plus_restore_xMin": 22.0e3, "config_isomip_plus_restore_xMax": 30.0e3}),
    ("isomip_plus_ssh_rx1", 20264006, "isomip_plus", (13, 7), 10, 0, True, {
        "config_iterative_init_variable": "ssh", "config_use_rx1_constraint": True,
        "config_rx1_max": 2.5, "config_rx1_outer_iter_count": 5, "config_rx1_inner_iter_count": 4,
        "config_isomip_plus_minimum_levels": 3, "config_isomip_plus_restore_xMin": 24.0e3,
        "config_isomip_plus_restore_xMax": 32.0e3}),
)


def fields_of(case: dict) -> tuple:
    piece = case["config"]["oracle_init_piece"]
    if piece in ("rx1", "haney"):
        return RX1_FIELDS
    if piece == "isomip_plus":
        return ISOMIP_FIELDS
    return SHARED_FIELDS if piece == "shared" else CASE_FIELDS


def _uniform(rs: np.random.RandomState, low: float, high: float, size=None):
    """``rs.uniform``'s draw with the scaling done here: numpy's own
    ``low + (high - low) * u`` may be contracted to a fused multiply-add on one
    platform and not another, and the inputs' bytes are pinned."""
    u = rs.random_sample(size)
    return np.float64(low) + np.float64(high - low) * u


def _planar_mesh(nx: int, ny: int, rs: np.random.RandomState) -> dict:
    """A doubly indexed hexagonal layout's planar coordinates (x right, y up),
    slightly perturbed, with three edges a cell, two vertices a cell, and
    edge lengths drawn about the cell spacing."""
    dc = 10.0e3 * (1.0 + 0.2 * rs.random_sample())
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    x = dc * (i + 0.5 * (j % 2)) + 13.0e3
    y = dc * math.sqrt(3.0) / 2.0 * j - 4.0e3
    x = x.ravel() + _uniform(rs, -0.02, 0.02, nx * ny) * dc
    y = y.ravel() + _uniform(rs, -0.02, 0.02, nx * ny) * dc
    return {"dc": dc, "x": x, "y": y}


def _make_rx1_case(name, seed, piece, cells, n_levels, overrides, precision) -> dict:
    """A hexagonal torus with some land culled away (sentinel neighbours), some
    land columns kept (``maxLevelCell`` 0) and a few cells flagged in
    ``cullCell``; rough bathymetry (some below the grid), and an ice shelf (a
    blob with land ice, a depressed ssh, some cells under a fraction below
    the mask's threshold). ``haney``: zMid of z* columns over the bathymetry."""
    rs = np.random.RandomState(seed)
    real = PRECISIONS[precision]
    nl = n_levels
    m = _hex_mesh(*cells, 0.08, nl, rs)
    nc, ne = m["nCells"], m["nEdges"]
    config = {**RX1_CONFIG, "oracle_init_piece": piece, **overrides}
    dims = {"nCells": nc, "nEdges": ne, "nVertLevels": nl, "maxEdges": m["maxEdges"]}
    case = {"name": name, "precision": precision, "dims": dims, "config": config, "dt": 0.0}
    layers = np.sort(_uniform(rs, 8.0, 90.0, nl))
    ref = np.cumsum(layers)
    bottom = np.zeros(nc + 1)
    bottom[:nc] = ref[-1] * _uniform(rs, 0.04, 1.15, nc)  # some below the grid
    bottom[: nc // 6] = ref[min(2, nl - 1)] * _uniform(rs, 0.3, 1.0, nc // 6)  # shallow shelf columns
    rs.shuffle(bottom[:nc])
    mlc = np.zeros(nc + 1, np.int32)
    mlc[:nc] = np.minimum(np.searchsorted(ref, bottom[:nc]) + 1, nl)
    land = rs.choice(np.arange(3, nc), max(1, nc // 20), replace=False)
    mlc[land] = 0
    cull = np.zeros(nc + 1, np.int32)
    cull[rs.choice(np.arange(3, nc), max(1, nc // 25), replace=False)] = 1
    # an ice shelf: a blob grown from one cell through cellsOnCell
    coc = m["cellsOnCell"]
    blob, front = {0}, [0]
    for _ in range(2):
        front = [int(n) - 1 for c in front for n in coc[c, :m["nEdgesOnCell"][c]] if int(n) <= nc
                 and int(n) - 1 not in blob]
        blob.update(front)
    blob = np.array(sorted(blob))
    ice = np.zeros(nc + 1)
    ice[blob] = _uniform(rs, 0.3, 1.0, blob.size)
    ice[blob[::4]] = 1.0e-7  # below the mask's threshold
    ssh = _uniform(rs, -0.5, 0.5, nc + 1)
    shelf = ice > 1.0e-6
    ssh[shelf] = -np.minimum(0.6 * bottom[shelf], _uniform(rs, 20.0, 400.0, int(shelf.sum())))
    values = {**{k: m[k] for k in ("nCells", "nEdges", "maxEdges", "nEdgesOnCell", "cellsOnCell", "edgesOnCell",
                                   "cellsOnEdge")},
              "nVertLevels": nl, "maxLevelCell": mlc, "cullCell": cull, "bottomDepth": bottom,
              "refBottomDepth": ref, "refLayerThickness": layers, "ssh": ssh, "landIceFraction": ice}
    if piece == "haney":
        z_mid = _uniform(rs, -1.0e3, 1.0e3, (nc + 1, nl))
        for c in range(nc):
            if mlc[c] > 0:
                stretch = (ssh[c] + bottom[c]) / bottom[c]
                top = ssh[c] - np.concatenate(([0.0], np.cumsum(stretch * layers)))
                z_mid[c] = 0.5 * (top[:-1] + top[1:])
        values["zMid"] = z_mid
    pools: dict[str, dict] = {}
    for pool, field, kind, fshape in RX1_FIELDS:
        if kind in (DIM, DIMS) or field in values:
            value = values[field]
        elif kind == SCRATCH:
            value = None
        elif kind == INT:
            value = rs.randint(-5, 50, _stream.shape(case, fshape)).astype(np.int32)
        else:
            value = _uniform(rs, -1.0e3, 1.0e3, _stream.shape(case, fshape))
        if kind == REAL and value is not None:
            value = np.asarray(value).astype(real)
        elif kind == INT:
            value = np.ascontiguousarray(value, np.int32).reshape(_stream.shape(case, fshape))
        pools.setdefault(pool, {})[field] = value
    case["pools"] = pools
    return case


def _isomip_topography(rs: np.random.RandomState, x_cells: np.ndarray, y_cells: np.ndarray, dc: float,
                       nx: int, ny: int) -> dict:
    """A synthetic ISOMIP+-like geometry on an (nx, ny) grid (C arrays (ny, nx)),
    with no transcendental function (the inputs' bytes are host independent):
    grounded ice in the west and a land wall in the south (``landFraction``
    with fractional edges), a floating shelf whose draft rises to the calving
    front and keeps above the bed (touching it in places), open ocean in the
    east over a bed deepening below the grid's deepest level, a shallow
    bank, and a keel deeper than the grid in a trough. The grid stops short of the mesh's ends (the interpolation clamps)."""
    def axis(lo, hi, n):
        w = _uniform(rs, 0.6, 1.4, n - 1)
        return lo + (hi - lo) * np.concatenate(([0.0], np.cumsum(w))) / w.sum()

    tx = axis(x_cells.min() + 0.3 * dc, x_cells.max() - 0.4 * dc, nx)
    ty = axis(y_cells.min() + 0.25 * dc, y_cells.max() - 0.3 * dc, ny)
    s = (tx - tx[0]) / (tx[-1] - tx[0])
    t = (ty - ty[0]) / (ty[-1] - ty[0])
    S, T = np.meshgrid(s, t, indexing="xy")
    bed = -(200.0 + 900.0 * S - 300.0 * S * S) - 120.0 * T * (1.0 - T) + _uniform(rs, -15.0, 15.0, S.shape)
    bank = (S > 0.8) & (S < 0.9) & (T > 0.55)
    bed[bank] = -40.0 + _uniform(rs, -5.0, 5.0, int(bank.sum()))
    land = np.maximum(np.clip((0.16 - S) / 0.08, 0.0, 1.0), np.clip((0.14 - T) / 0.1, 0.0, 1.0))
    floating = np.clip((0.68 - S) / 0.08, 0.0, 1.0) * (1.0 - land)
    draft = np.where(S < 0.7, -(420.0 - 600.0 * S), 0.0)
    draft = np.maximum(draft, bed + 4.0)
    draft[S < 0.1] = bed[S < 0.1]
    keel = (S > 0.45) & (S < 0.56) & (T > 0.7)  # a keel in a trough below the grid: ssh held above its bottom
    bed[keel], draft[keel] = -900.0, -760.0
    mask = np.clip((0.72 - S) / 0.1, 0.0, 1.0)
    mask[(S > 0.73) & (S < 0.78)] = 0.008  # below modifySSHMask's threshold
    return {"x": tx, "y": ty, "Z_bed": bed, "Z_ice_draft": draft, "landFraction": land,
            "floatingIceFraction": floating, "smoothedDraftMask": mask}


def _make_isomip_case(name, seed, piece, cells, n_levels, debug, overrides, precision) -> dict:
    """ocn_init_setup_isomip_plus on a hexagonal torus (connectivity from
    hex_mesh, axial coordinates about 2 km apart) over the synthetic geometry
    of :func:`_isomip_topography`; every other field noise. The land ice
    pressure (read by the ``ssh`` iteration) is a load of up to about 400 m."""
    rs = np.random.RandomState(seed)
    real = PRECISIONS[precision]
    nl = n_levels
    nq, nr = cells
    m = _hex_mesh(nq, nr, 0.0, nl, rs)
    nc, ne, nv = m["nCells"], m["nEdges"], m["nVertices"]
    config = {**ISOMIP_CONFIG, "oracle_init_piece": piece, "config_isomip_plus_vert_levels": nl, **overrides}
    dc = 2.0e3 * (1.0 + 0.1 * rs.random_sample())
    q, r = np.divmod(np.arange(nc), nr)
    x = np.append(5.0e3 + dc * (q + 0.5 * r), 0.0)
    y = np.append(1.0e3 + dc * (0.5 * np.sqrt(3.0)) * r, 0.0)
    nx, ny = 2 * nq + 3, nr + 3
    topo = _isomip_topography(rs, x[:nc], y[:nc], dc, nx, ny)
    dims = {"nCells": nc, "nEdges": ne, "nVertices": nv, "nVertLevels": nl, "maxEdges": m["maxEdges"],
            "nTracers": 2, "nxTopo": nx, "nyTopo": ny}
    case = {"name": name, "precision": precision, "dims": dims, "config": config, "dt": 0.0}
    cull = np.zeros(nc + 1, np.int32)
    cull[rs.choice(np.arange(3, nc), 2, replace=False)] = 1
    values = {**{k: m[k] for k in ("nCells", "nEdges", "nVertices", "maxEdges", "nEdgesOnCell", "cellsOnCell",
                                   "edgesOnCell", "cellsOnEdge")},
              "nVertLevels": nl, "xCell": x, "yCell": y, "cullCell": cull,
              "landIcePressure": _uniform(rs, 0.0, 4.0e6, nc + 1),
              "index_temperature": 1, "index_salinity": 2, "index_tracer1": 1, **topo}
    absent = set(ISOMIP_ABSENT.get(name, ()))
    if not debug:
        absent.add(("tracers", "debugTracers"))
    pools: dict[str, dict] = {}
    for pool, field, kind, fshape in ISOMIP_FIELDS:
        if (pool, field) in absent:
            value = None
        elif kind in (DIM, DIMS) or field in values:
            value = values[field]
        elif kind == SCRATCH:
            value = None
        elif kind == INT:
            value = rs.randint(-5, 50, _stream.shape(case, fshape)).astype(np.int32)
        else:
            value = _uniform(rs, -1.0e3, 1.0e3, _stream.shape(case, fshape))
        if kind == REAL and value is not None:
            value = np.asarray(value).astype(real).reshape(_stream.shape(case, fshape))
        elif kind == INT and value is not None:
            value = np.ascontiguousarray(value, np.int32).reshape(_stream.shape(case, fshape))
        pools.setdefault(pool, {})[field] = value
    case["pools"] = pools
    return case


def make_case(name, seed, piece, cells, n_levels, halo, debug, overrides, precision="r4") -> dict:
    if piece in ("rx1", "haney"):
        return _make_rx1_case(name, seed, piece, cells, n_levels, overrides, precision)
    if piece == "isomip_plus":
        return _make_isomip_case(name, seed, piece, cells, n_levels, debug, overrides, precision)
    rs = np.random.RandomState(seed)
    real = PRECISIONS[precision]
    nl = n_levels
    grid = _planar_mesh(*cells, rs)
    nc = grid["x"].size
    ne, nv = 3 * nc, 2 * nc
    config = {**BASE_CONFIG, "oracle_init_piece": piece, "mesh:on_a_sphere": False,
              **{k: v for k, v in overrides.items()}}
    dims = {"nCells": nc, "nEdges": ne, "nVertices": nv, "nVertLevels": nl, "nTracers": 2}
    case = {"name": name, "precision": precision, "dims": dims, "config": config, "dt": 0.0}
    order = rs.permutation(nc)  # the halo is a random share of the cells, not a band
    x = np.append(grid["x"][order], 0.0)
    y = np.append(grid["y"][order], 0.0)
    values: dict = {"nCells": nc, "nEdges": ne, "nVertices": nv, "nVertLevels": nl, "nVertLevelsP1": nl + 1,
                    "nCellsSolve": nc - halo, "nEdgesSolve": ne - 3 * halo, "xCell": x, "yCell": y}
    if piece == "shared":
        ref = np.cumsum(_uniform(rs, 5.0, 60.0, nl))
        mlc = np.zeros(nc + 1, np.int32)
        mlc[:nc] = rs.randint(0, nl + 1, nc)
        mlc[:3] = (nl, 1, 0)
        bottom = np.zeros(nc + 1)
        for c in range(nc):
            k = mlc[c]
            top = ref[k - 2] if k >= 2 else 0.0
            bottom[c] = top + (ref[k - 1] - top) * _uniform(rs, 0.02, 1.0) if k >= 1 else _uniform(rs, 0.0, ref[0])
        bottom[nc] = 0.0
        # the shared extents: the markers cull cells within 0.8 of edgeMin of them
        edge_min = 0.5 * grid["dc"]
        config.update({"oracle_xMin": float(x[:nc].min()), "oracle_xMax": float(x[:nc].max()),
                       "oracle_yMin": float(y[:nc].min()), "oracle_yMax": float(y[:nc].max()),
                       "oracle_edgeMin": float(edge_min)})
        density = np.append(_uniform(rs, 0.2, 3.0, nc), 0.0)
        density[rs.randint(nc)] = 3.0
        cells_on_edge = np.zeros((ne + 1, 2), np.int32)
        cells_on_edge[:ne] = rs.randint(1, nc + 1, (ne, 2))
        cells_on_edge[:ne:7, 1] = nc + 1  # a boundary edge's missing cell
        values.update({
            "refBottomDepth": ref, "bottomDepth": bottom, "maxLevelCell": mlc,
            "cullCell": (rs.random_sample(nc + 1) < 0.1).astype(np.int32),
            "pbcBottomDepth": bottom.copy(), "pbcMaxLevelCell": mlc.copy(),
            "pbcErr": np.full(nc + 1, -7, np.int32), "zErr": np.full(nc + 1, -7, np.int32),
            "meshDensity": density, "cellsOnEdge": cells_on_edge,
            "ssh": _uniform(rs, -3.0, 3.0, nc + 1),
        })
    else:
        dc_edge = np.append(grid["dc"] * _uniform(rs, 0.9, 1.1, ne), 0.0)
        if halo:
            dc_edge[ne - 3 * halo:ne] *= 0.5  # shorter than any owned edge: a halo-inclusive minimum shows
        # latitude and longitude about (35 N, 0 E), 0.3 rad either side, for the spherical cases
        y_mid, x_mid = 0.5 * (y[:nc].min() + y[:nc].max()), 0.5 * (x[:nc].min() + x[:nc].max())
        y_half, x_half = 0.5 * (y[:nc].max() - y[:nc].min()), 0.5 * (x[:nc].max() - x[:nc].min())
        lat = np.append(math.radians(35.0) + 0.3 * ((y[:nc] - y_mid) / y_half), 0.0)
        lon = np.append(0.3 * ((x[:nc] - x_mid) / x_half), 0.0)
        values.update({
            "nVerticesSolve": nv - 2 * halo, "latCell": lat, "lonCell": lon,
            "latEdge": _uniform(rs, -1.2, 1.2, ne + 1), "latVertex": _uniform(rs, -1.2, 1.2, nv + 1),
            "yEdge": _uniform(rs, float(y[:nc].min()), float(y[:nc].max()), ne + 1),
            "yVertex": _uniform(rs, float(y[:nc].min()), float(y[:nc].max()), nv + 1),
            "dcEdge": dc_edge, "maxLevelCell": rs.randint(-3, nl + 3, nc + 1).astype(np.int32),
            "cullCell": (rs.random_sample(nc + 1) < 0.05).astype(np.int32),
            "index_temperature": 1, "index_salinity": 2, "index_tracer1": 1,
        })
        if not debug:
            values["debugTracers"] = None
    pools: dict[str, dict] = {}
    for pool, field, kind, fshape in fields_of(case):
        if kind in (DIM, DIMS) or field in values:
            value = values[field]
        elif kind == INT:
            value = rs.randint(-5, 50, _stream.shape(case, fshape)).astype(np.int32)
        else:
            value = _uniform(rs, -1.0e3, 1.0e3, _stream.shape(case, fshape))
        if kind == REAL and value is not None:
            value = np.asarray(value).astype(real)
        pools.setdefault(pool, {})[field] = value
    case["pools"] = pools
    return case


def cases(precision: str = "r4") -> list[dict]:
    return [make_case(*row, precision=precision) for row in CASES]


def input_bytes(case: dict) -> bytes:
    return _stream.input_bytes(fields_of(case), case)


def input_digest(case: dict) -> str:
    return hashlib.sha256(input_bytes(case)).hexdigest()


def read_outputs(raw: bytes, case: dict) -> dict[str, np.ndarray]:
    return _stream.read_outputs(fields_of(case), raw, case)


word_mismatches = _stream.word_mismatches


def load_fixture(precision: str) -> dict[str, dict[str, np.ndarray]]:
    return _tend.load_fixture(precision, FIXTURE_DIR)


def calls_double_trig(case: dict) -> bool:
    """Whether the case's port calls glibc's binary64 sin or cos (RKIND 8 only)."""
    from woof.hex.mpas_ocean import init_v842
    return case["precision"] == "r8" and case["config"].get("config_init_configuration") in init_v842.TRIG_CASES


def runs(case: dict) -> bool:
    """Whether this checkout runs the case word for word: a case whose RKIND 8
    port calls binary64 sin or cos needs the glibc opt-in (exact mode)."""
    from woof.hex.mpas_ice import rkind
    return not calls_double_trig(case) or rkind.trig64()


def run_gpu(case: dict, configs: dict | None = None) -> dict[str, np.ndarray]:
    """Run woof.hex.mpas_ocean.init_v842 on ``case`` as run_init.F90 drives the
    Fortran; every array by the allocation it was given to. A case that calls
    binary64 trig runs in exact mode (the glibc words) unless ``configs`` says
    otherwise."""
    import cupy as cp
    from woof.hex.mpas_ocean import init_v842

    fields = fields_of(case)
    dev = _stream.on_device(fields, case)
    given = {(pool, name): dev[pool][name] for pool, name, kind, _ in fields
             if kind in (REAL, INT) and dev[pool][name] is not None}
    config = dict(case["config"])
    if configs is None and calls_double_trig(case):
        config["config_physics_mode"] = "exact"
    config.update(configs or {})
    if config["oracle_init_piece"] == "shared":
        init_v842.oracle_shared(pools=dev, configs=config)
    elif config["oracle_init_piece"] == "rx1":
        init_v842.oracle_rx1(pools=dev, configs=config)
    elif config["oracle_init_piece"] == "haney":
        init_v842.oracle_haney(pools=dev, configs=config)
    else:
        init_v842.init_mode_run(pools=dev, configs=config)
    return {f"{pool}/{name}": cp.asnumpy(array) for (pool, name), array in given.items()}


def measure(precision: str, reference: dict | None = None) -> dict[str, dict[str, int]]:
    """Word mismatches per case and field, over the cases this checkout runs."""
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference, runs=runs)
