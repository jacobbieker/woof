! Drive MPAS-Ocean v8.4.2's init mode on one block and write every field word
! back: the reference the GPU port of the init mode is held against.
!
!   run_init INPUT.bin OUTPUT.bin
!
! INPUT.bin is written by woof.verify.mpas_ocean_init_oracle in
! oracle_stream.F90's self-describing layout.  The character config
! 'oracle_init_piece' picks what is driven:
!
!   'case'    ocn_init_mode_run's case calls (mpas_ocn_init_mode.F:257-271,
!             the cases this oracle compiles), each of which returns unless
!             config_init_configuration names it.
!   'shared'  the shared machinery the cases and the realistic
!             configurations call: ocn_generate_vertical_grid for every grid
!             whose output field ('verticalMesh/interfaceLocations_<grid>')
!             the stream carries; per cell, ocn_alter_bottomDepth_for_pbcs on
!             'mesh/pbcBottomDepth' and 'mesh/pbcMaxLevelCell', then
!             ocn_compute_layerThickness_zMid_from_bottomDepth three ways
!             (bare, with restingThickness, with restingThickness and ssh);
!             the five cell markers in their source order; and the forward
!             mode's maximum mesh density (mpas_ocn_forward_mode.F:296-308,
!             transcribed) with ocn_init_routines_compute_mesh_scaling (cut
!             verbatim).
!   'rx1'     ocn_init_vertical_grid_with_max_rx1 (the Haney-number
!             constrained vertical grid ocn_init_ssh_and_landIcePressure
!             calls), on the stream's ssh, bottomDepth and landIceFraction.
!   'haney'   ocn_compute_Haney_number on the stream's ssh and zMid.
!   'isomip_plus'  the init mode's isomip_plus case: ocn_equation_of_state_init,
!             ocn_init_validate_isomip_plus (which takes the topography's
!             extents) and ocn_init_setup_isomip_plus, the topography file
!             read from the stream's 'topography' pool (stubs_io.F90).
!
! OUTPUT.bin holds every real and integer field's words in the input's order.
program run_init
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use mpas_log
  use mpas_dmpar
  use ocn_constants
  use ocn_init_vertical_grids
  use ocn_init_cell_markers
  use ocn_init_routines_cut
  use ocn_init_baroclinic_channel
  use ocn_init_lock_exchange
  use ocn_init_overflow
  use ocn_init_internal_waves
  use ocn_init_sea_mount
  use ocn_init_soma
  use ocn_init_ziso
  use ocn_init_isomip_plus
  use ocn_equation_of_state
  use mpas_io, only: stub_topography_pool
  use oracle_stream
  implicit none
  type(oracle_pools) :: pools
  type(oracle_field), allocatable :: fields(:)
  type(domain_type), pointer :: domain
  type(MPAS_pool_type), pointer :: meshPool, diagnosticsPool, statePool, verticalMeshPool
  real(kind=RKIND) :: dt
  integer :: err
  character(len=StrKIND), pointer :: piece
  character(len=1024) :: inPath, outPath

  call get_command_argument(1, inPath)
  call get_command_argument(2, outPath)
  call read_stream(inPath, dt, pools, fields)
  allocate(domain)
  allocate(domain % blocklist)
  allocate(domain % blocklist % structs)
  allocate(domain % dminfo)
  domain % configs => pools % configs
  domain % packages => pools % packages
  domain % blocklist % configs => pools % configs
  domain % blocklist % dimensions => pool_named(pools, 'mesh')
  call stub_pool_put_subpool(domain % blocklist % structs, 'state', pool_named(pools, 'state'))
  call stub_pool_put_subpool(domain % blocklist % structs, 'diagnostics', pool_named(pools, 'diagnostics'))
  call stub_pool_put_subpool(domain % blocklist % structs, 'mesh', pool_named(pools, 'mesh'))
  call stub_pool_put_subpool(domain % blocklist % structs, 'verticalMesh', pool_named(pools, 'verticalMesh'))
  call stub_pool_put_subpool(domain % blocklist % structs, 'forcing', pool_named(pools, 'forcing'))
  call stub_pool_put_subpool(domain % blocklist % structs, 'scratch', pool_named(pools, 'scratch'))
  meshPool => pool_named(pools, 'mesh')
  statePool => pool_named(pools, 'state')
  diagnosticsPool => pool_named(pools, 'diagnostics')
  verticalMeshPool => pool_named(pools, 'verticalMesh')

  call ocn_constants_init(pools % configs, pools % packages)
  call mpas_pool_get_config(pools % configs, 'oracle_init_piece', piece)
  err = 0
  if (trim(piece) == 'case') then
     call ocn_init_setup_baroclinic_channel(domain, err)
     if (err /= 0) stop 13
     call ocn_init_setup_lock_exchange(domain, err)
     if (err /= 0) stop 13
     call ocn_init_setup_overflow(domain, err)
     if (err /= 0) stop 13
     call ocn_init_setup_internal_waves(domain, err)
     if (err /= 0) stop 13
     call ocn_init_setup_sea_mount(domain, err)
     if (err /= 0) stop 13
     call ocn_init_setup_soma(domain, err)
     if (err /= 0) stop 13
     call ocn_init_setup_ziso(domain, err)
     if (err /= 0) stop 13
  else if (trim(piece) == 'shared') then
     call shared()
  else if (trim(piece) == 'rx1') then
     call ocn_init_vertical_grid_with_max_rx1(domain, err)
     if (err /= 0) stop 13
  else if (trim(piece) == 'haney') then
     call ocn_compute_Haney_number(domain, err)
     if (err /= 0) stop 13
  else if (trim(piece) == 'isomip_plus') then
     call ocn_equation_of_state_init(err)
     if (err /= 0) stop 13
     stub_topography_pool => pool_named(pools, 'topography')
     allocate(domain % iocontext)
     call ocn_init_validate_isomip_plus(pools % configs, pools % packages, domain % iocontext, err)
     if (err /= 0) stop 13
     call ocn_init_setup_isomip_plus(domain, err)
     if (err /= 0) stop 13
  else
     stop 12
  end if
  call write_stream(outPath, fields)

contains

  subroutine shared()
    character(len=16), parameter :: grids(5) = [character(len=16) :: 'uniform', '60layerPHC', '42layerWOCE', &
         '100layerACMEv1', '1dCVTgenerator']
    real(kind=RKIND), dimension(:), pointer :: interfaceLocations, bottomDepth, pbcBottomDepth, ssh, &
         meshDensity, refBottomDepth
    real(kind=RKIND), dimension(:,:), pointer :: ltBare, zMidBare, ltRest, zMidRest, restRest, ltSsh, zMidSsh, &
         restSsh
    integer, dimension(:), pointer :: maxLevelCell, pbcMaxLevelCell, pbcErr, zErr
    integer, pointer :: nCells, nVertLevels
    real(kind=RKIND), pointer :: oracle_xMin, oracle_xMax, oracle_yMin, oracle_yMax, oracle_edgeMin
    real(kind=RKIND), pointer :: config_maxMeshDensity
    logical, pointer :: config_hmix_scaleWithMesh
    real(kind=RKIND) :: maxDensity, maxDensity_global
    integer :: i, iCell, e

    do i = 1, size(grids)
       if (stub_pool_has(verticalMeshPool, 'interfaceLocations_' // trim(grids(i)))) then
          call mpas_pool_get_array(verticalMeshPool, 'interfaceLocations_' // trim(grids(i)), interfaceLocations)
          call ocn_generate_vertical_grid(trim(grids(i)), interfaceLocations, pools % configs)
       end if
    end do

    call mpas_pool_get_dimension(meshPool, 'nCells', nCells)
    call mpas_pool_get_dimension(meshPool, 'nVertLevels', nVertLevels)
    call mpas_pool_get_array(meshPool, 'refBottomDepth', refBottomDepth)
    call mpas_pool_get_array(meshPool, 'bottomDepth', bottomDepth)
    call mpas_pool_get_array(meshPool, 'maxLevelCell', maxLevelCell)
    call mpas_pool_get_array(meshPool, 'pbcBottomDepth', pbcBottomDepth)
    call mpas_pool_get_array(meshPool, 'pbcMaxLevelCell', pbcMaxLevelCell)
    call mpas_pool_get_array(meshPool, 'pbcErr', pbcErr)
    call mpas_pool_get_array(meshPool, 'zErr', zErr)
    call mpas_pool_get_array(statePool, 'ssh', ssh, 1)
    call mpas_pool_get_array(diagnosticsPool, 'ltBare', ltBare)
    call mpas_pool_get_array(diagnosticsPool, 'zMidBare', zMidBare)
    call mpas_pool_get_array(diagnosticsPool, 'ltRest', ltRest)
    call mpas_pool_get_array(diagnosticsPool, 'zMidRest', zMidRest)
    call mpas_pool_get_array(diagnosticsPool, 'restRest', restRest)
    call mpas_pool_get_array(diagnosticsPool, 'ltSsh', ltSsh)
    call mpas_pool_get_array(diagnosticsPool, 'zMidSsh', zMidSsh)
    call mpas_pool_get_array(diagnosticsPool, 'restSsh', restSsh)
    do iCell = 1, nCells
       call ocn_alter_bottomDepth_for_pbcs(pbcBottomDepth(iCell), refBottomDepth, pbcMaxLevelCell(iCell), &
            pbcErr(iCell))
       call ocn_compute_layerThickness_zMid_from_bottomDepth(ltBare(:, iCell), zMidBare(:, iCell), refBottomDepth, &
            bottomDepth(iCell), maxLevelCell(iCell), nVertLevels, e)
       zErr(iCell) = e
       call ocn_compute_layerThickness_zMid_from_bottomDepth(ltRest(:, iCell), zMidRest(:, iCell), refBottomDepth, &
            bottomDepth(iCell), maxLevelCell(iCell), nVertLevels, e, restingThickness=restRest(:, iCell))
       zErr(iCell) = zErr(iCell) + 2 * e
       call ocn_compute_layerThickness_zMid_from_bottomDepth(ltSsh(:, iCell), zMidSsh(:, iCell), refBottomDepth, &
            bottomDepth(iCell), maxLevelCell(iCell), nVertLevels, e, restingThickness=restSsh(:, iCell), &
            ssh=ssh(iCell))
       zErr(iCell) = zErr(iCell) + 4 * e
    end do

    call mpas_pool_get_config(pools % configs, 'oracle_xMin', oracle_xMin)
    call mpas_pool_get_config(pools % configs, 'oracle_xMax', oracle_xMax)
    call mpas_pool_get_config(pools % configs, 'oracle_yMin', oracle_yMin)
    call mpas_pool_get_config(pools % configs, 'oracle_yMax', oracle_yMax)
    call mpas_pool_get_config(pools % configs, 'oracle_edgeMin', oracle_edgeMin)
    call ocn_mark_north_boundary(meshPool, oracle_yMax, oracle_edgeMin, err)
    call ocn_mark_south_boundary(meshPool, oracle_yMin, oracle_edgeMin, err)
    call ocn_mark_east_boundary(meshPool, oracle_xMax, oracle_edgeMin, err)
    call ocn_mark_west_boundary(meshPool, oracle_xMin, oracle_edgeMin, err)
    call ocn_mark_maxlevelcell(meshPool, err)

    ! ocn_forward_mode_init (mpas_ocn_forward_mode.F:296-308), one block
    call mpas_pool_get_config(pools % configs, 'config_maxMeshDensity', config_maxMeshDensity)
    call mpas_pool_get_config(pools % configs, 'config_hmix_scaleWithMesh', config_hmix_scaleWithMesh)
    if (config_maxMeshDensity < 0.0_RKIND) then
       maxDensity = -1
       call mpas_pool_get_array(meshPool, 'meshDensity', meshDensity)
       maxDensity = max(maxDensity, maxval(meshDensity))
       call mpas_dmpar_max_real(domain % dminfo, maxDensity, maxDensity_global)
       config_maxMeshDensity = maxDensity_global
    end if
    call ocn_init_routines_compute_mesh_scaling(meshPool, config_hmix_scaleWithMesh, config_maxMeshDensity)
  end subroutine shared

end program run_init
