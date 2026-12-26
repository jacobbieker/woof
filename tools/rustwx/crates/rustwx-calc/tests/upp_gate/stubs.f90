module params_mod
  real, parameter :: pq0=379.90516, a2=17.2693882, a3=273.16, a4=35.86
end module
module ctlblk_mod
  integer :: me=0, im=1, jsta_2l=1, jend_2u=1, lm=1, lp1=2, jsta=1, jend=1, ista=1, iend=1, ista_2l=1, iend_2u=1
  real :: pthresh=0.0
end module
module rnfile
  real, allocatable :: store(:)
contains
  subroutine fill_rn_mod(rn)
    real, intent(out) :: rn(*)
    integer :: i
    do i=1,size(store)
      rn(i)=store(i)
    end do
  end subroutine
end module
subroutine fill_rn(rn)
  use rnfile
  real, intent(out) :: rn(*)
  call fill_rn_mod(rn)
end subroutine
