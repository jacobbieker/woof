! Service-only stub for the standalone v4.8.1 NTU oracle.  WRF's own
! preprocessing (inc/wrf_error_fatal macro) turns module_mp_ntu's
! wrf_error_fatal calls into wrf_error_fatal3(file, line, message); the
! oracle stops with a nonzero code if a fatal branch is ever reached.
module module_wrf_error
  implicit none
end module module_wrf_error

subroutine wrf_error_fatal3(file, line, message)
  implicit none
  character(len=*), intent(in) :: file, message
  integer, intent(in) :: line
  write(0, '(A,A,A,I0,A,A)') 'wrf_error_fatal: ', trim(file), ':', line, ': ', trim(message)
  error stop 7
end subroutine wrf_error_fatal3

subroutine wrf_error_fatal(message)
  implicit none
  character(len=*), intent(in) :: message
  write(0, '(A,A)') 'wrf_error_fatal: ', trim(message)
  error stop 7
end subroutine wrf_error_fatal
