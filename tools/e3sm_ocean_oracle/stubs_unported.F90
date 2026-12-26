! Stand-ins for the E3SM v3.2.0 MPAS-Ocean modules this oracle does not
! compile: the ones that need code E3SM vendors as submodules (CVMix, GOTM,
! MARBL, the DMS and MacroMolecules BGC, SHTNS, PPR) or that read forcing
! streams (CFC).  The modules that reach them (mpas_ocn_vmix.F,
! mpas_ocn_tendency.F, mpas_ocn_time_average_coupled.F,
! mpas_ocn_time_integration_split.F) are compiled verbatim against these.
!
! Each stand-in keeps the module's public names and, where the original
! returns early when its feature is off, that early return (an _init records
! the switch, as the original does); with the feature on it stops by name.
! The dummy arguments follow the call sites' ranks and types.  No arithmetic.

module e3sm_unported
  implicit none
  private
  public :: refuse_unported
contains
  subroutine refuse_unported(name)
    character(len=*), intent(in) :: name
    print *, 'oracle stub: ', name, ' is not compiled into the E3SM ocean oracle'
    stop 9
  end subroutine refuse_unported
end module e3sm_unported

#ifndef E3SM_CVMIX
module ocn_vmix_cvmix
  ! mpas_ocn_vmix_cvmix.F: CVMix (E3SM pins CVMix-src 52aac958; compiled with
  ! CVMIX_SOURCE at RKIND 8)
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use ocn_config
  use e3sm_unported
  implicit none
  private
  public :: ocn_vmix_coefs_cvmix_build, ocn_vmix_cvmix_init
  logical :: cvmixOn
contains
  subroutine ocn_vmix_coefs_cvmix_build(meshPool, statePool, forcingPool, err, timeLevelIn)
    type (mpas_pool_type), intent(in) :: meshPool
    type (mpas_pool_type), intent(inout) :: statePool, forcingPool
    integer, intent(out) :: err
    integer, intent(in), optional :: timeLevelIn
    err = 0
    if ( .not. cvmixOn ) return
    call refuse_unported('ocn_vmix_coefs_cvmix_build (config_use_cvmix)')
  end subroutine ocn_vmix_coefs_cvmix_build

  subroutine ocn_vmix_cvmix_init(domain, err)
    type (domain_type), intent(inout) :: domain
    integer, intent(out) :: err
    err = 0
    cvmixOn = config_use_cvmix
    if (.not. config_use_cvmix) return
    call refuse_unported('ocn_vmix_cvmix_init (config_use_cvmix)')
  end subroutine ocn_vmix_cvmix_init
end module ocn_vmix_cvmix
#endif

#ifndef E3SM_GOTM
module ocn_vmix_gotm
  ! mpas_ocn_vmix_gotm.F: GOTM (E3SM's GOTMcode submodule; compiled
  ! with GOTM_SOURCE at RKIND 8)
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use ocn_config
  use e3sm_unported
  implicit none
  private
  public :: ocn_vmix_coefs_gotm_build, ocn_vmix_gotm_init, ocn_vmix_gotm_finalize
  logical :: gotmOn
contains
  subroutine ocn_vmix_coefs_gotm_build(statePool, forcingPool, err, timeLevelIn)
    type (mpas_pool_type), intent(inout) :: statePool, forcingPool
    integer, intent(out) :: err
    integer, intent(in), optional :: timeLevelIn
    err = 0
    if ( .not. gotmOn ) return
    call refuse_unported('ocn_vmix_coefs_gotm_build (config_use_gotm)')
  end subroutine ocn_vmix_coefs_gotm_build

  subroutine ocn_vmix_gotm_init(domain, err)
    type (domain_type), intent(inout) :: domain
    integer, intent(out) :: err
    err = 0
    gotmOn = config_use_gotm
    if (.not. gotmOn) return
    call refuse_unported('ocn_vmix_gotm_init (config_use_gotm)')
  end subroutine ocn_vmix_gotm_init

  subroutine ocn_vmix_gotm_finalize(domain, err)
    type (domain_type), intent(inout) :: domain
    integer, intent(out) :: err
    err = 0
    if (.not. gotmOn) return
    call refuse_unported('ocn_vmix_gotm_finalize (config_use_gotm)')
  end subroutine ocn_vmix_gotm_finalize
end module ocn_vmix_gotm
#endif

module ocn_tracer_ecosys
  ! mpas_ocn_tracer_ecosys.F: MARBL
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use e3sm_unported
  implicit none
  private
  public :: ocn_tracer_ecosys_compute, ocn_tracer_ecosys_surface_flux_compute, ocn_tracer_ecosys_init
  integer, public :: numColumnsMax
  integer, public :: po4_ind_MPAS, no3_ind_MPAS, sio3_ind_MPAS, nh4_ind_MPAS, fe_ind_MPAS, dic_ind_MPAS, &
                     doc_ind_MPAS, docr_ind_MPAS, spC_ind_MPAS, diatC_ind_MPAS, phaeoC_ind_MPAS
contains
  subroutine ocn_tracer_ecosys_compute(activeTracers, ecosysTracers, forcingPool, nTracersEcosys, nCellsSolve, &
                                       latCell, minLevelCell, maxLevelCell, nVertLevels, layerThickness, zMid, &
                                       indexTemperature, indexSalinity, ecosysTracersTend, err)
    real (kind=RKIND), dimension(:,:,:), intent(in) :: activeTracers, ecosysTracers
    type (mpas_pool_type), intent(inout) :: forcingPool
    integer, intent(in) :: nTracersEcosys, nCellsSolve, nVertLevels, indexTemperature, indexSalinity
    real (kind=RKIND), dimension(:), intent(in) :: latCell
    integer, dimension(:), intent(in) :: minLevelCell, maxLevelCell
    real (kind=RKIND), dimension(:,:), intent(in) :: layerThickness, zMid
    real (kind=RKIND), dimension(:,:,:), intent(inout) :: ecosysTracersTend
    integer, intent(out) :: err
    err = 0
    call refuse_unported('ocn_tracer_ecosys_compute')
  end subroutine ocn_tracer_ecosys_compute

  subroutine ocn_tracer_ecosys_surface_flux_compute(activeTracers, ecosysTracers, forcingPool, nTracersEcosys, &
                                                    nCellsSolve, zMid, minLevelCell, indexTemperature, &
                                                    indexSalinity, ecosysSurfaceFlux, err)
    real (kind=RKIND), dimension(:,:,:), intent(in) :: activeTracers, ecosysTracers
    type (mpas_pool_type), intent(inout) :: forcingPool
    integer, intent(in) :: nTracersEcosys, nCellsSolve, indexTemperature, indexSalinity
    real (kind=RKIND), dimension(:,:), intent(in) :: zMid
    integer, dimension(:), intent(in) :: minLevelCell
    real (kind=RKIND), dimension(:,:), intent(inout) :: ecosysSurfaceFlux
    integer, intent(out) :: err
    err = 0
    call refuse_unported('ocn_tracer_ecosys_surface_flux_compute')
  end subroutine ocn_tracer_ecosys_surface_flux_compute

  subroutine ocn_tracer_ecosys_init(domain, err)
    type (domain_type), intent(inout) :: domain
    integer, intent(out) :: err
    err = 0
  end subroutine ocn_tracer_ecosys_init
end module ocn_tracer_ecosys

module ocn_tracer_DMS
  ! mpas_ocn_tracer_DMS.F: the BGC submodule's dms_mod
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use e3sm_unported
  implicit none
  private
  public :: ocn_tracer_DMS_compute, ocn_tracer_DMS_surface_flux_compute, ocn_tracer_DMS_init
  type, public :: DMS_indices_type
    integer :: dms_ind = 0, dmsp_ind = 0
  end type DMS_indices_type
  type(DMS_indices_type), public :: dmsIndices
contains
  subroutine ocn_tracer_DMS_compute(activeTracers, DMSTracers, nTracersDMS, ecosysTracers, nTracersEcosys, &
                                    forcingPool, nCellsSolve, minLevelCell, maxLevelCell, nVertLevels, &
                                    layerThickness, indexTemperature, indexSalinity, DMSTracersTend, err)
    real (kind=RKIND), dimension(:,:,:), intent(in) :: activeTracers, DMSTracers, ecosysTracers
    integer, intent(in) :: nTracersDMS, nTracersEcosys, nCellsSolve, nVertLevels, indexTemperature, indexSalinity
    type (mpas_pool_type), intent(inout) :: forcingPool
    integer, dimension(:), intent(in) :: minLevelCell, maxLevelCell
    real (kind=RKIND), dimension(:,:), intent(in) :: layerThickness
    real (kind=RKIND), dimension(:,:,:), intent(inout) :: DMSTracersTend
    integer, intent(out) :: err
    err = 0
    call refuse_unported('ocn_tracer_DMS_compute')
  end subroutine ocn_tracer_DMS_compute

  subroutine ocn_tracer_DMS_surface_flux_compute(activeTracers, DMSTracers, forcingPool, nTracersDMS, &
                                                 nCellsSolve, zMid, minLevelCell, indexTemperature, indexSalinity, &
                                                 DMSSurfaceFlux, DMSSurfaceFluxRemoved, err)
    real (kind=RKIND), dimension(:,:,:), intent(in) :: activeTracers, DMSTracers
    type (mpas_pool_type), intent(inout) :: forcingPool
    integer, intent(in) :: nTracersDMS, nCellsSolve, indexTemperature, indexSalinity
    real (kind=RKIND), dimension(:,:), intent(in) :: zMid
    integer, dimension(:), intent(in) :: minLevelCell
    real (kind=RKIND), dimension(:,:), intent(inout) :: DMSSurfaceFlux, DMSSurfaceFluxRemoved
    integer, intent(out) :: err
    err = 0
    call refuse_unported('ocn_tracer_DMS_surface_flux_compute')
  end subroutine ocn_tracer_DMS_surface_flux_compute

  subroutine ocn_tracer_DMS_init(domain, err)
    type (domain_type), intent(inout) :: domain
    integer, intent(out) :: err
    err = 0
  end subroutine ocn_tracer_DMS_init
end module ocn_tracer_DMS

module ocn_tracer_MacroMolecules
  ! mpas_ocn_tracer_MacroMolecules.F: the BGC submodule's macros_mod
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use e3sm_unported
  implicit none
  private
  public :: ocn_tracer_MacroMolecules_compute, ocn_tracer_MacroMolecules_surface_flux_compute, &
            ocn_tracer_MacroMolecules_init
  type, public :: MACROS_indices_type
    integer :: prot_ind = 0, poly_ind = 0, lip_ind = 0
  end type MACROS_indices_type
  type(MACROS_indices_type), public :: macrosIndices
contains
  subroutine ocn_tracer_MacroMolecules_compute(MacroMoleculesTracers, nTracersMacroMolecules, ecosysTracers, &
                                               nTracersEcosys, forcingPool, nCellsSolve, minLevelCell, &
                                               maxLevelCell, nVertLevels, layerThickness, &
                                               MacroMoleculesTracersTend, err)
    real (kind=RKIND), dimension(:,:,:), intent(in) :: MacroMoleculesTracers, ecosysTracers
    integer, intent(in) :: nTracersMacroMolecules, nTracersEcosys, nCellsSolve, nVertLevels
    type (mpas_pool_type), intent(inout) :: forcingPool
    integer, dimension(:), intent(in) :: minLevelCell, maxLevelCell
    real (kind=RKIND), dimension(:,:), intent(in) :: layerThickness
    real (kind=RKIND), dimension(:,:,:), intent(inout) :: MacroMoleculesTracersTend
    integer, intent(out) :: err
    err = 0
    call refuse_unported('ocn_tracer_MacroMolecules_compute')
  end subroutine ocn_tracer_MacroMolecules_compute

  subroutine ocn_tracer_MacroMolecules_surface_flux_compute(activeTracers, MacroMoleculesTracers, forcingPool, &
                                                            nTracersMacroMolecules, nCellsSolve, zMid, &
                                                            indexTemperature, indexSalinity, &
                                                            MacroMoleculesSurfaceFlux, err)
    real (kind=RKIND), dimension(:,:,:), intent(in) :: activeTracers, MacroMoleculesTracers
    type (mpas_pool_type), intent(inout) :: forcingPool
    integer, intent(in) :: nTracersMacroMolecules, nCellsSolve, indexTemperature, indexSalinity
    real (kind=RKIND), dimension(:,:), intent(in) :: zMid
    real (kind=RKIND), dimension(:,:), intent(inout) :: MacroMoleculesSurfaceFlux
    integer, intent(out) :: err
    err = 0
    call refuse_unported('ocn_tracer_MacroMolecules_surface_flux_compute')
  end subroutine ocn_tracer_MacroMolecules_surface_flux_compute

  subroutine ocn_tracer_MacroMolecules_init(domain, err)
    type (domain_type), intent(inout) :: domain
    integer, intent(out) :: err
    err = 0
  end subroutine ocn_tracer_MacroMolecules_init
end module ocn_tracer_MacroMolecules

module ocn_tracer_CFC
  ! mpas_ocn_tracer_CFC.F: reads its atmospheric history from a forcing stream
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use e3sm_unported
  implicit none
  private
  public :: ocn_tracer_CFC_compute, ocn_tracer_CFC_surface_flux_compute, ocn_tracer_CFC_init
contains
  subroutine ocn_tracer_CFC_compute(err)
    integer, intent(out) :: err
    err = 0
    call refuse_unported('ocn_tracer_CFC_compute')
  end subroutine ocn_tracer_CFC_compute

  subroutine ocn_tracer_CFC_surface_flux_compute(activeTracers, CFCTracers, forcingPool, nTracersCFC, &
                                                 nCellsSolve, indexTemperature, indexSalinity, CFCSurfaceFlux, &
                                                 indexCFC11, indexCFC12, err)
    real (kind=RKIND), dimension(:,:,:), intent(in) :: activeTracers, CFCTracers
    type (mpas_pool_type), intent(inout) :: forcingPool
    integer, intent(in) :: nTracersCFC, nCellsSolve, indexTemperature, indexSalinity, indexCFC11, indexCFC12
    real (kind=RKIND), dimension(:,:), intent(inout) :: CFCSurfaceFlux
    integer, intent(out) :: err
    err = 0
    call refuse_unported('ocn_tracer_CFC_surface_flux_compute')
  end subroutine ocn_tracer_CFC_surface_flux_compute

  subroutine ocn_tracer_CFC_init(domain, err)
    type (domain_type), intent(inout) :: domain
    integer, intent(out) :: err
    err = 0
  end subroutine ocn_tracer_CFC_init
end module ocn_tracer_CFC

module ocn_vel_self_attraction_loading
  ! mpas_ocn_vel_self_attraction_loading.F: SHTNS spherical harmonics (plan E5)
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use e3sm_unported
  implicit none
  private
  public :: ocn_compute_self_attraction_loading, ocn_vel_self_attraction_loading_init
contains
  subroutine ocn_compute_self_attraction_loading(domain, forcingPool, dminfo, ssh, surfacePressure, err)
    type (domain_type), intent(inout) :: domain
    type (mpas_pool_type), intent(inout) :: forcingPool
    type (dm_info), intent(in) :: dminfo
    real (kind=RKIND), dimension(:), intent(in) :: ssh, surfacePressure
    integer, intent(out) :: err
    err = 0
    call refuse_unported('ocn_compute_self_attraction_loading')
  end subroutine ocn_compute_self_attraction_loading

  subroutine ocn_vel_self_attraction_loading_init(domain, err)
    type (domain_type), intent(inout) :: domain
    integer, intent(out) :: err
    err = 0
  end subroutine ocn_vel_self_attraction_loading_init
end module ocn_vel_self_attraction_loading

#ifndef E3SM_VERTICAL_REMAP
module ocn_vertical_remap
  ! mpas_ocn_vertical_remap.F: PPR (config_vert_advection_method 'remap', plan E3)
  use mpas_kind_types
  use mpas_derived_types
  use e3sm_unported
  implicit none
  private
  public :: ocn_remap_vert_state, ocn_vertical_remap_init
contains
  subroutine ocn_remap_vert_state(block, err)
    type (block_type), intent(in) :: block
    integer, intent(out) :: err
    err = 0
    call refuse_unported('ocn_remap_vert_state')
  end subroutine ocn_remap_vert_state

  subroutine ocn_vertical_remap_init(err)
    integer, intent(out) :: err
    err = 0
    call refuse_unported('ocn_vertical_remap_init')
  end subroutine ocn_vertical_remap_init
end module ocn_vertical_remap
#endif

module ocn_time_varying_forcing
  ! mpas_ocn_time_varying_forcing.F: forcing read from streams; RK4 asks for it at every stage
  use mpas_derived_types
  use ocn_config
  use e3sm_unported
  implicit none
  private
  public :: ocn_time_varying_forcing_get
contains
  subroutine ocn_time_varying_forcing_get(streamManager, domain, simulationClock)
    type (MPAS_streamManager_type), intent(inout) :: streamManager
    type (domain_type) :: domain
    type (MPAS_clock_type) :: simulationClock
    if (config_use_time_varying_atmospheric_forcing .or. config_use_time_varying_land_ice_forcing) &
      call refuse_unported('ocn_time_varying_forcing_get')
  end subroutine ocn_time_varying_forcing_get
end module ocn_time_varying_forcing
