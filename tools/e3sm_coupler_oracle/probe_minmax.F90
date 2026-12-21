! gfortran's MAX and MIN on the values where the two orders of a comparison
! part (+0, -0, a NaN): every ordered pair of variables, then scheme 0's
! call forms with a literal. Writes hexadecimal words; reads its operands
! from volatile storage so nothing is folded. Built with the oracle's flags
! (-O0 -ffp-contract=off):
!
!   gfortran -O0 -ffp-contract=off probe_minmax.F90 -o probe_minmax && ./probe_minmax
program probe_minmax
  use, intrinsic :: iso_fortran_env, only: int64, real64
  implicit none
  ! +0, -0, a quiet NaN, 1
  integer(int64), parameter :: words(4) = [0_int64, ishft(1_int64, 63), 9221120237041090560_int64, &
                                           4607182418800017408_int64]
  real(real64), volatile :: v(4), a, b
  integer :: i, j
  do i = 1, 4
     v(i) = transfer(words(i), 1.0_real64)
  end do
  do i = 1, 4
     do j = 1, 4
        a = v(i)
        b = v(j)
        call put('max', max(a, b))
        call put('min', min(a, b))
     end do
  end do
  a = v(3)
  call put('max(x,0.01)', max(a, 0.01_real64))
  call put('max(1.0,x)', max(1.0_real64, a))
  call put('max(x,1.0)', max(a, 1.0_real64))
  call put('min(x,2.0)', min(a, 2.0_real64))
  call put('min(x,10.0)', min(a, 10.0_real64))
contains
  subroutine put(name, x)
    character(len=*), intent(in) :: name
    real(real64), intent(in) :: x
    if (name == 'max' .or. name == 'min') then
       print '(a,1x,z16.16,1x,z16.16,1x,z16.16)', name, a, b, x
    else
       print '(a,1x,z16.16)', name, x
    end if
  end subroutine put
end program probe_minmax
