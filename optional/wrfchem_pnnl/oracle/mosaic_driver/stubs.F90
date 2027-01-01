! WOOF-OPTIN: wrfchem_pnnl
! What the MOSAIC driver oracle stands in for: WRF's services, and the modules the extracted driver routines USE whose code
! these runs never reach.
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

! The namelist keys the MOSAIC driver, dry deposition, emissions and GOCART dust modules read (Registry types and
! defaults; the harness sets the ones it varies).
module module_configure
  use module_state_description
  implicit none
  type grid_config_rec_type
    integer :: chem_opt = 0, n2o5_hetchem = 0, mosaic_aerchem_optaa = 1, aerchem_onoff = 1
    integer :: mozart_ph_diag = 0, emiss_opt = 0, emiss_inpt_opt = 1, kemit = 9, num_soil_layers = 5
    integer :: start_month = 3, biomass_burn_opt = 0, gaschem_onoff = 1, phot_opt = 0
  end type grid_config_rec_type
end module module_configure

! Only named by init_data_mosaic_ptr's USE line.
module module_scalar_tables
  use module_state_description, only: num_chem
  character(len=256) :: chem_dname_table(1, num_chem)
end module module_scalar_tables

! MOSAIC2 runs only when mosaic_aerchem_optaa's ones digit is 2 (it is 1 here).
module module_mosaic2_driver
contains
  subroutine mosaic2_aerchem_driver(id, curr_secs, ktau, dtstep, ktauc, dtstepc, config_flags, &
      t_phy, rho_phy, p_phy, moist, chem, &
      ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte)
    type(*), dimension(..) :: id, curr_secs, ktau, dtstep, ktauc, dtstepc, config_flags, &
      t_phy, rho_phy, p_phy, moist, chem, &
      ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte
    error stop 'mosaic2_aerchem_driver: MOSAIC2 is not run here'
  end subroutine mosaic2_aerchem_driver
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
