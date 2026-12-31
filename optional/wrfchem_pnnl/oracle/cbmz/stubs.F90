! WOOF-OPTIN: wrfchem_pnnl
! What the CBM-Z oracle stands in for: WRF's services, the namelist type, and the routines the extracted code
! names but these runs never reach.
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

! cbmz_addemiss_anthro calls it only when its own parameter cbmz_addemiss_masscheck > 0 (it is -1).
subroutine addemiss_masscheck()
  error stop 'addemiss_masscheck: not built here'
end subroutine addemiss_masscheck

! The namelist keys the CBM-Z files read (Registry types and defaults; the harness sets the ones it varies).
module module_configure
  use module_state_description
  implicit none
  type grid_config_rec_type
    integer :: chem_opt = 0, bio_emiss_opt = 0, emiss_inpt_opt = 1, kemit = 9, chem_in_opt = 0, gas_ic_opt = 1
  end type grid_config_rec_type
end module module_configure

! cbmz_init_wrf_mixrats calls bdy_chem_value only without CASENAME 4 (the file defines it).
module module_input_chem_data
contains
  subroutine bdy_chem_value(chem_bv, z, nch, numgas)
    real :: chem_bv, z
    integer :: nch, numgas
    error stop 'bdy_chem_value: not built here'
  end subroutine bdy_chem_value
end module module_input_chem_data
