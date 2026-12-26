! Prints the words gfortran's sin, cos, asin and pow calls return in the oracle's build (not
! constant-folded: the arguments come from the command line). build.sh runs it and compares with
! glibc_trig_probe.expected, glibc 2.39's words for arguments where Apple's libm differs: a build
! whose calls did not reach glibc's words (or glibc_trig_host.o) stops.
!
!   probe_glibc_trig sin X | cos X | asin X | pow X Y
program probe_glibc_trig
  implicit none
  character(len=64) :: f, a, b
  real(8) :: x, y, r
  call get_command_argument(1, f)
  call get_command_argument(2, a)
  read(a, *) x
  select case (trim(f))
  case ('sin'); r = sin(x)
  case ('cos'); r = cos(x)
  case ('asin'); r = asin(x)
  case ('pow'); call get_command_argument(3, b); read(b, *) y; r = x**y
  case default; stop 2
  end select
  write(*, '(a,1x,z16.16)') trim(f), transfer(r, 0_8)
end program probe_glibc_trig
