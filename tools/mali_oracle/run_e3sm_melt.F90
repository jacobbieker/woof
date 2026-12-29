! Drive E3SM MALI's li_basal_melt_floating_ice on one block and write every
! output word: the reference woof.hex.mpas_ice.iceshelf_melt_e3sm is held to.
!
!   run_e3sm_melt INPUT.bin OUTPUT.bin
!
! INPUT.bin is written by woof.verify.mali_melt_oracle. The driver calls
! li_calculate_mask on the input ice, writes those masks (the port starts from
! them), then makes the one call. Cell fields have the model's extra word past
! nCells: no ice.

program run_e3sm_melt
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use mpas_log, only: stub_log_errors
  use li_setup, only: liConfigs
  use li_mask, only: li_calculate_mask
  use li_iceshelf_melt, only: li_basal_melt_floating_ice
  implicit none

  type(domain_type) :: domain
  type(block_type), pointer :: block
  type(MPAS_pool_type), pointer :: structs, mesh, geometry, velocity, scratch, configs
  integer, pointer :: nCells, nEdges, nVertices, nVertInterfaces, nCellsSolve, vertexDegree, nOceanLayers, numHalos
  integer :: maxEdges, optionFlag, salinityFlag, errMask, errMelt, u, i
  real(kind=RKIND), dimension(:), pointer :: s
  real(kind=RKIND), pointer :: daysSinceStart, gamma0, meltK
  character(len=StrKIND), pointer :: velocitySolver, meltOption, frontOption, salinitySource
  logical, pointer :: printThermalInfo
  integer, dimension(:), pointer :: nEdgesOnCell, cellMask, vertexMask, edgeMask, indexToCellID, basin, &
       connectedOceanMask, seedMask, growMask, iceCellMask
  integer, dimension(:), allocatable :: cellMaskIn
  integer, dimension(:,:), pointer :: cellsOnCell, cellsOnVertex, cellsOnEdge, edgesOnCell
  real(kind=RKIND), dimension(:), pointer :: xCell, areaCell, thickness, bedTopography, lowerSurface, deltaT, &
       offset, floatingBasalMassBal, TFdraft, Sdraft, zOcean
  real(kind=RKIND), dimension(:,:), pointer :: TF3d, S3d
  integer, parameter :: nReal = 27
  character(len=64), dimension(nReal), parameter :: names = [character(len=64) :: &
       "config_ice_density", "config_ocean_density", "config_sea_level", "config_dynamic_thickness", &
       "config_thermal_thickness", "config_invalid_value_TF", &
       "config_temperature_profile_melt_scale_factor", "config_temperature_profile_sill_elevation", &
       "config_temperature_profile_plume_thickness", "config_temperature_profile_draft_slope", &
       "config_temperature_profile_thermocline_upper_depth", "config_temperature_profile_thermocline_upper_temp", &
       "config_temperature_profile_thermocline_lower_depth", "config_temperature_profile_thermocline_lower_temp", &
       "config_temperature_profile_variability_amplitude", "config_temperature_profile_variability_period", &
       "config_temperature_profile_variability_phase", "config_temperature_profile_GL_depth_fraction", &
       "config_ismip7_melt_sin_slope", "config_ismip7_melt_salinity", "config_ismip7_melt_coriolis", &
       "config_bmlt_float_flux", "config_bmlt_float_xlimit", "config_basal_mass_bal_seroussi_amplitude", &
       "config_basal_mass_bal_seroussi_period", "config_basal_mass_bal_seroussi_phase", "config_print_unused"]
  character(len=1024) :: inPath, outPath

  call get_command_argument(1, inPath)
  call get_command_argument(2, outPath)
  allocate(nCells, nEdges, nVertices, nVertInterfaces, nCellsSolve, vertexDegree, nOceanLayers, numHalos)
  allocate(daysSinceStart, gamma0, meltK, velocitySolver, meltOption, frontOption, salinitySource, printThermalInfo)
  open(newunit=u, file=trim(inPath), access='stream', form='unformatted', status='old')
  read(u) nCells, nEdges, nVertices, maxEdges, nOceanLayers, optionFlag, salinityFlag
  allocate(s(nReal))
  s = 1.0_RKIND
  read(u) s(1:nReal-1), daysSinceStart, gamma0, meltK
  nCellsSolve = nCells
  nVertInterfaces = 2
  vertexDegree = 3
  numHalos = 3
  velocitySolver = 'sia'
  frontOption = 'none'
  printThermalInfo = .false.
  select case (optionFlag)
  case (1)
     meltOption = 'temperature_profile'
  case (2)
     meltOption = 'ismip6'
  case (3)
     meltOption = 'ismip7'
  end select
  salinitySource = 'constant'
  if (salinityFlag == 1) salinitySource = 'data'

  allocate(nEdgesOnCell(nCells+1), cellsOnCell(maxEdges,nCells+1), cellsOnVertex(3,nVertices), cellsOnEdge(2,nEdges), &
       edgesOnCell(maxEdges,nCells+1), cellMask(nCells+1), vertexMask(nVertices), edgeMask(nEdges), &
       indexToCellID(nCells+1), basin(nCells+1), connectedOceanMask(nCells+1), seedMask(nCells+1), growMask(nCells+1), &
       iceCellMask(nCells+1), cellMaskIn(nCells))
  nEdgesOnCell = 0
  cellsOnCell = nCells + 1
  edgesOnCell = 0
  basin = 0
  cellMask = 0
  vertexMask = 0
  edgeMask = 0
  connectedOceanMask = 0
  seedMask = 0
  growMask = 0
  iceCellMask = 0
  indexToCellID = (/ (i, i = 1, nCells + 1) /)
  read(u) nEdgesOnCell(1:nCells), cellsOnCell(:,1:nCells), cellsOnVertex, cellsOnEdge, edgesOnCell(:,1:nCells), &
       basin(1:nCells)
  allocate(xCell(nCells+1), areaCell(nCells+1), thickness(nCells+1), bedTopography(nCells+1), lowerSurface(nCells+1), &
       deltaT(nCells+1), offset(nCells+1), floatingBasalMassBal(nCells+1), TFdraft(nCells+1), Sdraft(nCells+1), &
       zOcean(nOceanLayers), TF3d(nOceanLayers,nCells+1), S3d(nOceanLayers,nCells+1))
  xCell = 0.0_RKIND
  areaCell = 0.0_RKIND
  thickness = 0.0_RKIND
  bedTopography = 0.0_RKIND
  lowerSurface = 0.0_RKIND
  deltaT = 0.0_RKIND
  offset = 0.0_RKIND
  TFdraft = 0.0_RKIND
  Sdraft = 0.0_RKIND
  TF3d = 0.0_RKIND
  S3d = 0.0_RKIND
  read(u) xCell(1:nCells), areaCell(1:nCells), thickness(1:nCells), bedTopography(1:nCells), lowerSurface(1:nCells), &
       deltaT(1:nCells), offset(1:nCells), zOcean, TF3d(:,1:nCells), S3d(:,1:nCells)
  close(u)
  floatingBasalMassBal = 0.0_RKIND

  allocate(structs, mesh, geometry, velocity, scratch, configs)
  call stub_pool_put_dimension(mesh, "nCells", nCells)
  call stub_pool_put_dimension(mesh, "nEdges", nEdges)
  call stub_pool_put_dimension(mesh, "nVertices", nVertices)
  call stub_pool_put_dimension(mesh, "nVertInterfaces", nVertInterfaces)
  call stub_pool_put_dimension(mesh, "nCellsSolve", nCellsSolve)
  call stub_pool_put_dimension(mesh, "vertexDegree", vertexDegree)
  call stub_pool_put_dimension(mesh, "nISMIP6OceanLayers", nOceanLayers)
  call stub_pool_put_array(mesh, "nEdgesOnCell", nEdgesOnCell)
  call stub_pool_put_array(mesh, "cellsOnCell", cellsOnCell)
  call stub_pool_put_array(mesh, "cellsOnVertex", cellsOnVertex)
  call stub_pool_put_array(mesh, "cellsOnEdge", cellsOnEdge)
  call stub_pool_put_array(mesh, "edgesOnCell", edgesOnCell)
  call stub_pool_put_array(mesh, "indexToCellID", indexToCellID)
  call stub_pool_put_array(mesh, "xCell", xCell)
  call stub_pool_put_array(mesh, "areaCell", areaCell)
  call stub_pool_put_array(mesh, "daysSinceStart", daysSinceStart)
  call stub_pool_put_array(geometry, "thickness", thickness)
  call stub_pool_put_array(geometry, "bedTopography", bedTopography)
  call stub_pool_put_array(geometry, "lowerSurface", lowerSurface)
  call stub_pool_put_array(geometry, "cellMask", cellMask)
  call stub_pool_put_array(geometry, "vertexMask", vertexMask)
  call stub_pool_put_array(geometry, "edgeMask", edgeMask)
  call stub_pool_put_array(geometry, "floatingBasalMassBal", floatingBasalMassBal)
  call stub_pool_put_array(geometry, "connectedOceanMask", connectedOceanMask)
  call stub_pool_put_array(geometry, "ismip6shelfMelt_basin", basin)
  call stub_pool_put_array(geometry, "ismip6shelfMelt_gamma0", gamma0)
  call stub_pool_put_array(geometry, "ismip6shelfMelt_deltaT", deltaT)
  call stub_pool_put_array(geometry, "ismip6shelfMelt_offset", offset)
  call stub_pool_put_array(geometry, "ismip6shelfMelt_TFdraft", TFdraft)
  call stub_pool_put_array(geometry, "ismip6shelfMelt_3dThermalForcing", TF3d)
  call stub_pool_put_array(geometry, "ismip6shelfMelt_zOcean", zOcean)
  call stub_pool_put_array(geometry, "ismip7shelfMelt_K", meltK)
  call stub_pool_put_array(geometry, "ismip7shelfMelt_3dSalinity", S3d)
  call stub_pool_put_array(geometry, "ismip7shelfMelt_Sdraft", Sdraft)
  call stub_pool_put_array(scratch, "seedMask", seedMask)
  call stub_pool_put_array(scratch, "growMask", growMask)
  call stub_pool_put_array(scratch, "iceCellMask", iceCellMask)
  call stub_pool_put_subpool(structs, "mesh", mesh)
  call stub_pool_put_subpool(structs, "geometry", geometry)
  call stub_pool_put_subpool(structs, "velocity", velocity)
  call stub_pool_put_subpool(structs, "scratch", scratch)
  do i = 1, nReal
     call put_real(trim(names(i)), i)
  end do
  call stub_pool_put_config(configs, "config_num_halos", numHalos)
  call stub_pool_put_config(configs, "config_velocity_solver", velocitySolver)
  call stub_pool_put_config(configs, "config_basal_mass_bal_float", meltOption)
  call stub_pool_put_config(configs, "config_front_mass_bal_grounded", frontOption)
  call stub_pool_put_config(configs, "config_ismip7_melt_salinity_source", salinitySource)
  call stub_pool_put_config(configs, "config_print_thermal_info", printThermalInfo)
  liConfigs => configs
  allocate(block)
  block % structs => structs
  block % configs => configs
  block % next => null()
  domain % blocklist => block
  domain % configs => configs
  allocate(domain % dminfo)

  call li_calculate_mask(mesh, velocity, geometry, errMask)
  cellMaskIn = cellMask(1:nCells)
  call li_basal_melt_floating_ice(domain, errMelt)

  open(newunit=u, file=trim(outPath), access='stream', form='unformatted', status='replace')
  write(u) errMask, errMelt, stub_log_errors
  write(u) cellMaskIn, connectedOceanMask(1:nCells)
  write(u) floatingBasalMassBal(1:nCells), TFdraft(1:nCells), Sdraft(1:nCells)
  close(u)

contains

  subroutine put_real(name, k)
    character(len=*), intent(in) :: name
    integer, intent(in) :: k
    real(kind=RKIND), pointer :: value
    allocate(value)
    value = s(k)
    call stub_pool_put_config(configs, name, value)
  end subroutine put_real
end program run_e3sm_melt
