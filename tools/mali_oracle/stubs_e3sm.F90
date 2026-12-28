! Stand-ins for the E3SM MALI oracles (build_e3sm.sh), beside stubs.F90:
! the modules that only hold variables or belong to parts of the model the
! drivers do not reach. They carry no arithmetic.

module li_setup
  use mpas_derived_types
  use mpas_pool_routines
  implicit none
  public
  type(MPAS_pool_type), pointer :: liConfigs => null()
end module li_setup

module li_config
  use mpas_kind_types
  implicit none
  public
  integer, save :: config_num_halos = 3, config_horiz_tracer_adv_order = 3
  real(kind=RKIND), save :: config_advection_coef_3rd_order = 0.25_RKIND
  logical, save :: config_check_tracer_monotonicity = .false.
end module li_config

module li_mesh
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use mpas_dmpar
  implicit none
  public
  logical, save :: onSphere = .false.
  real(kind=RKIND), save :: sphereRadius = 0.0_RKIND
  integer, save :: nCells, nEdges, nCellsSolve, maxEdges, maxEdges2, nVertLevels
  integer, dimension(:), allocatable, save :: nCellsHalo, nEdgesHalo, boundaryCell
  integer, dimension(:), pointer, save :: nEdgesOnCell, indexToCellID
  integer, dimension(:,:), pointer, save :: cellsOnEdge, verticesOnEdge, cellsOnCell, edgesOnCell, edgeSignOnCell
  real(kind=RKIND), dimension(:), pointer, save :: xCell, yCell, zCell, xVertex, yVertex, zVertex, dcEdge, dvEdge, &
       areaCell, angleEdge
end module li_mesh

! In place of libgfortran's MATMUL, whose words depend on the CPU: the build
! inlines MATMUL up to gfortran's size limit, so a call that arrives here is a
! build without -ffrontend-optimize or a matrix over the limit.
subroutine no_matmul_r4() bind(C, name='_gfortran_matmul_r4')
  error stop 'libgfortran MATMUL called'
end subroutine no_matmul_r4

subroutine no_matmul_r8() bind(C, name='_gfortran_matmul_r8')
  error stop 'libgfortran MATMUL called'
end subroutine no_matmul_r8
