! Drive E3SM MALI's transport of ice thickness and one tracer on one block and
! write every output word: the reference woof.hex.mpas_ice.fct_e3sm is held to.
!
!   run_e3sm_fct INPUT.bin OUTPUT.bin
!
! INPUT.bin is written by woof.verify.mali_fct_oracle. The calls are the
! model's, in its order: li_tracer_advection_fct_init (tracer_setup),
! li_tracer_advection_fct_shared_init (the time step), then the choice of
! transport, lines 480-541 of mpas_li_advection.F, included verbatim. Cell
! fields have the model's extra word past nCells: no ice, no tracer.

program run_e3sm_fct
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use mpas_dmpar
  use mpas_timer
  use mpas_log
  use li_setup, only: liConfigs
  use li_config
  use li_mesh
  use li_tracer_advection_fct_shared
  use li_tracer_advection_fct
  use li_advection_upwind
  implicit none

  type(domain_type) :: domain
  type(MPAS_pool_type), pointer :: meshPool, geometryPool, configs
  integer :: u, i, thicknessFlag, tracerFlag, nVertices, nTracers, err, err_tmp, errInit, errShared
  integer, pointer :: pCellsSolve, pEdges, pLevels, config_stats_cell_ID
  logical, pointer :: config_print_thickness_advection_info
  character(len=StrKIND) :: config_thickness_advection, config_tracer_advection
  real(kind=RKIND) :: dt
  integer, dimension(:), pointer :: cellMask, edgeMask, indexToEdgeID
  real(kind=RKIND), dimension(:,:), allocatable :: layerNormalVelocity, layerThicknessEdge, layerThickness, &
       layerThicknessOld, normalVelocity, layerThicknessEdgeFlux, tracer
  real(kind=RKIND), dimension(:,:,:), allocatable :: advectedTracers, advectedTracersOld, tend
  character(len=1024) :: inPath, outPath

  call get_command_argument(1, inPath)
  call get_command_argument(2, outPath)
  open(newunit=u, file=trim(inPath), access='stream', form='unformatted', status='old')
  read(u) nCells, nEdges, nVertices, nVertLevels, maxEdges, thicknessFlag, tracerFlag, config_horiz_tracer_adv_order
  read(u) dt, config_advection_coef_3rd_order
  nCellsSolve = nCells
  maxEdges2 = 2 * maxEdges
  allocate(nCellsHalo(4), nEdgesHalo(4), boundaryCell(nCells+1))
  nCellsHalo = nCells
  nEdgesHalo = nEdges
  config_thickness_advection = 'fo'
  if (thicknessFlag == 1) config_thickness_advection = 'fct'
  config_tracer_advection = 'none'
  if (tracerFlag == 1) config_tracer_advection = 'fct'

  allocate(nEdgesOnCell(nCells+1), indexToCellID(nCells+1), cellsOnEdge(2,nEdges), verticesOnEdge(2,nEdges), &
       cellsOnCell(maxEdges,nCells+1), edgesOnCell(maxEdges,nCells+1), edgeSignOnCell(maxEdges,nCells+1), &
       cellMask(nCells+1), edgeMask(nEdges), indexToEdgeID(nEdges))
  nEdgesOnCell = 0
  indexToCellID = 0
  cellsOnCell = nCells + 1
  edgesOnCell = 0
  edgeSignOnCell = 0
  cellMask = 0
  edgeMask = 0
  indexToEdgeID = (/ (i, i = 1, nEdges) /)
  read(u) nEdgesOnCell(1:nCells), indexToCellID(1:nCells), cellsOnEdge, verticesOnEdge, cellsOnCell(:,1:nCells), &
       edgesOnCell(:,1:nCells), edgeSignOnCell(:,1:nCells), cellMask(1:nCells)
  allocate(xCell(nCells+1), yCell(nCells+1), zCell(nCells+1), areaCell(nCells+1), xVertex(nVertices), &
       yVertex(nVertices), zVertex(nVertices), dcEdge(nEdges), dvEdge(nEdges), angleEdge(nEdges))
  xCell = 0.0_RKIND
  yCell = 0.0_RKIND
  zCell = 0.0_RKIND
  areaCell = 0.0_RKIND
  read(u) xCell(1:nCells), yCell(1:nCells), zCell(1:nCells), areaCell(1:nCells), xVertex, yVertex, zVertex, dcEdge, &
       dvEdge, angleEdge
  allocate(layerThickness(nVertLevels,nCells+1), layerThicknessOld(nVertLevels,nCells+1), tracer(nVertLevels,nCells+1), &
       layerNormalVelocity(nVertLevels,nEdges), layerThicknessEdge(nVertLevels,nEdges), &
       normalVelocity(nVertLevels,nEdges), layerThicknessEdgeFlux(nVertLevels,nEdges))
  layerThickness = 0.0_RKIND
  tracer = 0.0_RKIND
  normalVelocity = 0.0_RKIND
  layerThicknessEdgeFlux = 0.0_RKIND
  read(u) layerThickness(:,1:nCells), tracer(:,1:nCells), layerNormalVelocity, layerThicknessEdge
  close(u)

  allocate(meshPool, geometryPool, configs)
  allocate(pCellsSolve, pEdges, pLevels, config_stats_cell_ID, config_print_thickness_advection_info)
  pCellsSolve = nCells
  pEdges = nEdges
  pLevels = nVertLevels
  config_stats_cell_ID = 0
  config_print_thickness_advection_info = .false.
  call stub_pool_put_dimension(meshPool, "nCellsSolve", pCellsSolve)
  call stub_pool_put_dimension(meshPool, "nEdges", pEdges)
  call stub_pool_put_dimension(meshPool, "nVertLevels", pLevels)
  call stub_pool_put_array(meshPool, "nEdgesOnCell", nEdgesOnCell)
  call stub_pool_put_array(meshPool, "edgesOnCell", edgesOnCell)
  call stub_pool_put_array(meshPool, "edgeSignOnCell", edgeSignOnCell)
  call stub_pool_put_array(meshPool, "cellsOnEdge", cellsOnEdge)
  call stub_pool_put_array(meshPool, "dcEdge", dcEdge)
  call stub_pool_put_array(meshPool, "dvEdge", dvEdge)
  call stub_pool_put_array(meshPool, "areaCell", areaCell)
  call stub_pool_put_array(meshPool, "indexToCellID", indexToCellID)
  call stub_pool_put_array(meshPool, "indexToEdgeID", indexToEdgeID)
  call stub_pool_put_array(geometryPool, "cellMask", cellMask)
  call stub_pool_put_config(configs, "config_print_thickness_advection_info", config_print_thickness_advection_info)
  call stub_pool_put_config(configs, "config_stats_cell_ID", config_stats_cell_ID)
  liConfigs => configs

  ! tracer_setup: one tracer, then the layer thickness when it is transported as one
  nTracers = 1
  if (trim(config_thickness_advection) == 'fct') nTracers = 2
  allocate(advectedTracers(nTracers,nVertLevels,nCells+1), advectedTracersOld(nTracers,nVertLevels,nCells+1), &
       tend(nTracers,nVertLevels,nCells+1))
  advectedTracers(1,:,:) = tracer
  if (nTracers == 2) advectedTracers(2,:,:) = layerThickness
  tend = 0.0_RKIND
  call li_tracer_advection_fct_init(errInit)
  call li_tracer_advection_fct_shared_init(geometryPool, errShared)
  layerThicknessOld(:,:) = layerThickness(:,:)
  advectedTracersOld(:,:,:) = advectedTracers(:,:,:)
  err = 0
  err_tmp = 0
#include "transport.inc"

  open(newunit=u, file=trim(outPath), access='stream', form='unformatted', status='replace')
  write(u) errInit, errShared, ior(err, err_tmp), stub_log_errors
  write(u) nAdvCellsForEdge, advCellsForEdge
  write(u) advCoefs, advCoefs3rd, advMaskHighOrder(1,:), advMask2ndOrder(1,:)
  write(u) layerThickness(:,1:nCells), advectedTracers(1,:,1:nCells)
  close(u)
end program run_e3sm_fct
