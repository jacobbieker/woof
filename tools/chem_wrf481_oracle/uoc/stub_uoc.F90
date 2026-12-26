! Declarations-only stand-ins for what chem/module_uoc_dust.F USEs beyond the
! compiled WRF files: the registry-generated module_state_description and
! module_configure (dust indices and the three config fields the driver
! reads), the two land-surface modules' DRYSMC tables (both NSLTYPE = 30
! REAL arrays in WRF v4.8.1: phys/module_sf_noahlsm.F:47-49,
! phys/module_sf_ruclsm.F:31-33; the driver sets them per case as the land
! scheme's initialisation would), and the wrf_message/wrf_error_fatal hooks.
module module_state_description
  implicit none
  integer, parameter :: p_dust_1 = 2, p_dust_2 = 3, p_dust_3 = 4,          &
                        p_dust_4 = 5, p_dust_5 = 6, num_chem = 7
  integer, parameter :: p_edust1 = 2, p_edust2 = 3, p_edust3 = 4,          &
                        p_edust4 = 5, p_edust5 = 6, num_emis_dust = 6
end module module_state_description

module module_configure
  implicit none
  type grid_config_rec_type
    integer :: num_soil_cat = 16
    integer :: num_soil_layers = 4
    integer :: sf_surface_physics = 2
  end type grid_config_rec_type
end module module_configure

module module_sf_noahlsm
  implicit none
  integer, parameter :: NSLTYPE = 30
  real, dimension(1:NSLTYPE) :: DRYSMC = 0.
end module module_sf_noahlsm

module module_sf_ruclsm
  implicit none
  integer, parameter :: nsltype = 30
  real, dimension(1:nsltype) :: drysmc = 0.
end module module_sf_ruclsm

subroutine wrf_message(str)
  character(len=*), intent(in) :: str
end subroutine wrf_message

subroutine wrf_debug(level, str)
  integer, intent(in) :: level
  character(len=*), intent(in) :: str
end subroutine wrf_debug

subroutine wrf_error_fatal(str)
  character(len=*), intent(in) :: str
  write(0, *) 'wrf_error_fatal: ', trim(str)
  error stop 1
end subroutine wrf_error_fatal
