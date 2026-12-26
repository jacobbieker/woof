! WOOF-OPTIN: wrfchem_pnnl
! The WRF services the MOSAIC modules reference outside themselves.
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
