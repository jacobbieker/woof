! WOOF-OPTIN: wrfchem_pnnl
! What the MOSAIC column oracle stands in for: WRF's services, and the modules init_data_mosaic_asect and
! init_data_mosaic_ptr USE whose code the column never runs.
subroutine wrf_error_fatal(message)
  character(len=*), intent(in) :: message
  write(0, '(A)') trim(message)
  error stop 'wrf_error_fatal'
end subroutine wrf_error_fatal

subroutine wrf_message(message)
  character(len=*), intent(in) :: message
  write(0, '(A)') trim(message)
end subroutine wrf_message

subroutine wrf_debug(level, message)
  integer, intent(in) :: level
  character(len=*), intent(in) :: message
end subroutine wrf_debug

! The namelist keys the MOSAIC driver reads (Registry defaults; chem_opt 7 = CBMZ_MOSAIC_4BIN).
module module_configure
  use module_state_description
  implicit none
  type grid_config_rec_type
    integer :: chem_opt = 7, n2o5_hetchem = 0, mosaic_aerchem_optaa = 0, aerchem_onoff = 1
    integer :: mozart_ph_diag = 0
  end type grid_config_rec_type
end module module_configure

! Only named by init_data_mosaic_ptr's USE line.
module module_scalar_tables
  use module_state_description, only: num_chem
  character(len=256) :: chem_dname_table(1, num_chem)
end module module_scalar_tables

! MOSAIC2 is set up only when mosaic_aerchem_optaa's ones digit is 2 (it is 0 here).
module module_mosaic2_driver
contains
  subroutine init_data_mosaic2_asect(id, config_flags, is_aerosol, vbs_nbin)
    integer :: id, vbs_nbin(*)
    type(*) :: config_flags
    logical :: is_aerosol(*)
    error stop 'init_data_mosaic2_asect: MOSAIC2 is not set up here'
  end subroutine init_data_mosaic2_asect
end module module_mosaic2_driver

! initwet builds the impaction-scavenging tables, which only the wet scavenging reads.
module module_mosaic_wetscav
contains
  subroutine initwet(ntype_aer, nsize_aer, ncomp_aer, massptr_aer, dens_aer, numptr_aer, maxd_acomp, maxd_asize, &
                     maxd_atype, maxd_aphase, dcen_sect, sigmag_aer, waterptr_aer, dens_water_aer, scavimptblvol, &
                     scavimptblnum, nimptblgrow_mind, nimptblgrow_maxd, dlndg_nimptblgrow)
    integer :: ntype_aer, nsize_aer(*), ncomp_aer(*), massptr_aer(*), numptr_aer(*), maxd_acomp, maxd_asize, &
               maxd_atype, maxd_aphase, waterptr_aer(*), nimptblgrow_mind, nimptblgrow_maxd
    real :: dens_aer(*), dcen_sect(*), sigmag_aer(*), dens_water_aer, scavimptblvol(*), scavimptblnum(*), &
            dlndg_nimptblgrow
  end subroutine initwet
end module module_mosaic_wetscav
