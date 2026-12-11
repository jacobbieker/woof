! Stand-ins for the MPAS-Ocean modules mpas_ocn_tendency.F USEs that no
! oracle here compiles for real: the ecosystem tracer groups (with
! stand-ins for their tracer indices) and vertical mixing (the tracer
! restoring, decay, ideal age, TTD and variable short-wave modules are
! compiled for real since C3).  The land-ice fluxes' stand-in is
! stubs_land_ice.F90's.
!
! Every routine stops by name.  The dummy
! declarations are copied from the v8.4.2 sources so that mpas_ocn_tendency.F
! compiles against them unmodified.  Nothing here carries arithmetic.

module ocn_tracer_ecosys
  use mpas_kind_types
  use mpas_pool_routines
  implicit none
  private

  ! the group's tracer indices (mpas_ocn_time_average_coupled.F reads them
  ! when the group is on; it is not here)
  type, public :: ecosys_indices_stand_in
    integer :: diatC_ind = 1
    integer :: spC_ind = 1
    integer :: phaeoC_ind = 1
    integer :: dic_ind = 1
    integer :: sio3_ind = 1
    integer :: no3_ind = 1
    integer :: nh4_ind = 1
    integer :: fe_ind = 1
    integer :: donr_ind = 1
  end type ecosys_indices_stand_in
  type(ecosys_indices_stand_in), public :: ecosysIndices
  public :: ocn_tracer_ecosys_compute, ocn_tracer_ecosys_surface_flux_compute

contains

  subroutine ocn_tracer_ecosys_compute(activeTracers, ecosysTracers, forcingPool, nTracers, nCellsSolve, latCell, maxLevelCell, nVertLevels, layerThickness, zMid, indexTemperature, indexSalinity, ecosysTracersTend, err)
    integer, dimension(:), intent(in) :: maxLevelCell
    real (kind=RKIND), dimension(:), intent(in) :: latCell
    real (kind=RKIND), dimension(:,:), intent(in) :: zMid, layerThickness
    real (kind=RKIND), dimension(:,:,:), intent(in) :: ecosysTracers
    real (kind=RKIND), dimension(:,:,:), intent(in) :: activeTracers
    integer, intent(in) :: nTracers, nCellsSolve, nVertLevels, indexTemperature, indexSalinity
    type (mpas_pool_type), intent(inout) :: forcingPool
    real (kind=RKIND), dimension(:,:,:), intent(inout) :: ecosysTracersTend
    integer, intent(out) :: err
    print *, 'oracle stub: ocn_tracer_ecosys_compute is not compiled here'
    stop 8
  end subroutine ocn_tracer_ecosys_compute

  subroutine ocn_tracer_ecosys_surface_flux_compute(activeTracers, ecosysTracers, forcingPool, nTracers, nCellsSolve, zMid, indexTemperature, indexSalinity, ecosysSurfaceFlux, err)
    real (kind=RKIND), dimension(:,:), intent(in) :: zMid
    real (kind=RKIND), dimension(:,:), intent(inout) :: ecosysSurfaceFlux
    real (kind=RKIND), dimension(:,:,:), intent(in) :: ecosysTracers
    real (kind=RKIND), dimension(:,:,:), intent(in) :: activeTracers
    integer, intent(in) :: nTracers, nCellsSolve, indexTemperature, indexSalinity
    type (mpas_pool_type), intent(inout) :: forcingPool
    integer, intent(out) :: err
    print *, 'oracle stub: ocn_tracer_ecosys_surface_flux_compute is not compiled here'
    stop 8
  end subroutine ocn_tracer_ecosys_surface_flux_compute

end module ocn_tracer_ecosys

module ocn_tracer_DMS
  use mpas_kind_types
  use mpas_pool_routines
  implicit none
  private

  ! the group's tracer indices (mpas_ocn_time_average_coupled.F reads them
  ! when the group is on; it is not here)
  type, public :: dms_indices_stand_in
    integer :: dms_ind = 1
    integer :: dmsp_ind = 1
  end type dms_indices_stand_in
  type(dms_indices_stand_in), public :: dmsIndices
  public :: ocn_tracer_DMS_compute, ocn_tracer_DMS_surface_flux_compute

contains

  subroutine ocn_tracer_DMS_compute(activeTracers, DMSTracers, nTracersDMS, ecosysTracers, nTracersEcosys, forcingPool, nCellsSolve, maxLevelCell, nVertLevels, layerThickness, indexTemperature, indexSalinity, DMSTracersTend, err)
    integer, dimension(:), intent(in) :: maxLevelCell
    real (kind=RKIND), dimension(:,:), intent(in) :: layerThickness
    real (kind=RKIND), dimension(:,:,:), intent(in) :: DMSTracers
    real (kind=RKIND), dimension(:,:,:), intent(in) :: ecosysTracers
    real (kind=RKIND), dimension(:,:,:), intent(in) :: activeTracers
    type (mpas_pool_type), intent(in) :: forcingPool
    integer, intent(in) :: nTracersDMS, nTracersEcosys, nCellsSolve, nVertLevels
    integer, intent(in) :: indexTemperature, indexSalinity
    real (kind=RKIND), dimension(:,:,:), intent(inout) :: DMSTracersTend
    integer, intent(out) :: err
    print *, 'oracle stub: ocn_tracer_DMS_compute is not compiled here'
    stop 8
  end subroutine ocn_tracer_DMS_compute

  subroutine ocn_tracer_DMS_surface_flux_compute(activeTracers, DMSTracers, forcingPool, nTracers, nCellsSolve, zMid, indexTemperature, indexSalinity, DMSSurfaceFlux, DMSSurfaceFluxRemoved, err)
    real (kind=RKIND), dimension(:,:), intent(in) :: zMid
    real (kind=RKIND), dimension(:,:), intent(inout) :: DMSSurfaceFlux, DMSSurfaceFluxRemoved
    real (kind=RKIND), dimension(:,:,:), intent(in) :: DMSTracers
    real (kind=RKIND), dimension(:,:,:), intent(in) :: activeTracers
    integer, intent(in) :: nTracers, nCellsSolve, indexTemperature, indexSalinity
    type (mpas_pool_type), intent(inout) :: forcingPool
    integer, intent(out) :: err
    print *, 'oracle stub: ocn_tracer_DMS_surface_flux_compute is not compiled here'
    stop 8
  end subroutine ocn_tracer_DMS_surface_flux_compute

end module ocn_tracer_DMS

module ocn_tracer_MacroMolecules
  use mpas_kind_types
  use mpas_pool_routines
  implicit none
  private

  ! the group's tracer indices (mpas_ocn_time_average_coupled.F reads them
  ! when the group is on; it is not here)
  type, public :: macros_indices_stand_in
    integer :: poly_ind = 1
    integer :: lip_ind = 1
    integer :: prot_ind = 1
  end type macros_indices_stand_in
  type(macros_indices_stand_in), public :: macrosIndices
  public :: ocn_tracer_MacroMolecules_compute, ocn_tracer_MacroMolecules_surface_flux_compute

contains

  subroutine ocn_tracer_MacroMolecules_compute(MacroMoleculesTracers, nTracersMacroMolecules, ecosysTracers, nTracersEcosys, forcingPool, nCellsSolve, maxLevelCell, nVertLevels, layerThickness, MacroMoleculesTracersTend, err)
    integer, dimension(:), intent(in) :: maxLevelCell
    real (kind=RKIND), dimension(:,:), intent(in) :: layerThickness
    real (kind=RKIND), dimension(:,:,:), intent(in) :: MacroMoleculesTracers
    real (kind=RKIND), dimension(:,:,:), intent(in) :: ecosysTracers
    type (mpas_pool_type), intent(in) :: forcingPool
    integer, intent(in) :: nTracersMacroMolecules, nTracersEcosys, nCellsSolve, nVertLevels
    real (kind=RKIND), dimension(:,:,:), intent(inout) :: MacroMoleculesTracersTend
    integer, intent(out) :: err
    print *, 'oracle stub: ocn_tracer_MacroMolecules_compute is not compiled here'
    stop 8
  end subroutine ocn_tracer_MacroMolecules_compute

  subroutine ocn_tracer_MacroMolecules_surface_flux_compute(activeTracers, MacroMoleculesTracers, forcingPool, nTracers, nCellsSolve, zMid, indexTemperature, indexSalinity, MacroMoleculesSurfaceFlux, err)
    real (kind=RKIND), dimension(:,:), intent(in) :: zMid
    real (kind=RKIND), dimension(:,:), intent(inout) :: MacroMoleculesSurfaceFlux
    real (kind=RKIND), dimension(:,:,:), intent(in) :: MacroMoleculesTracers
    real (kind=RKIND), dimension(:,:,:), intent(in) :: activeTracers
    integer, intent(in) :: nTracers, nCellsSolve, indexTemperature, indexSalinity
    type (mpas_pool_type), intent(inout) :: forcingPool
    integer, intent(out) :: err
    print *, 'oracle stub: ocn_tracer_MacroMolecules_surface_flux_compute is not compiled here'
    stop 8
  end subroutine ocn_tracer_MacroMolecules_surface_flux_compute

end module ocn_tracer_MacroMolecules

module ocn_vmix
  use mpas_kind_types
  use mpas_pool_routines
  implicit none
  private

contains

end module ocn_vmix
