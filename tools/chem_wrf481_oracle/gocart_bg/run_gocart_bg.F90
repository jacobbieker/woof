! Runs WRF v4.8.1 convert_emiss.F's GOCART background section on one case:
! the read of wrf_gocart_backg (lines 382-460) and the vertical
! interpolation onto the grid's levels (lines 497-602), both included byte
! for byte by build.sh.  Case directory = the working directory:
!   dims.txt  ide jde kde p_top p00  (WRF's staggered domain ends)
!   znu.f32   kde-1 half-level eta values (raw float32, native order)
!   ht.f32    (ide-1)*(jde-1) mass-point terrain heights, i fastest
!   wrf_gocart_backg  prep_chem_sources' -gocartBG.bin
! writes backg_oh.f32, backg_h2o2.f32, backg_no3.f32 and pb.f32 as
! (ide-1, jde-1, kde-1) float32 arrays, i fastest (numpy (k, j, i)).
program run_gocart_bg
  use module_model_constants
  use oracle_gocart_bg_stub
  implicit none
  type(grid_t) :: grid
  type(config_t) :: config_flags
  integer :: ids, ide, jds, jde, kds, kde
  integer :: ips, ipe, jps, jpe, kps, kpe
  integer :: i, j, k, kw, kg, idum1, u
  real :: fac
  integer, parameter :: iklev = 55
  real, dimension(iklev) :: p_g
  real :: p00, t00, a, p_surf, p_top
  integer :: kbot, ktop
  real, allocatable, dimension(:) :: gocart_lev
  real, allocatable, dimension(:,:) :: tmp2
  real, allocatable, dimension(:,:,:) :: tmp_oh, tmp_no3, tmp_h2o2, tmp3
  real, allocatable :: mass(:,:), column(:)
  character(len=80) :: message

  open(newunit=u, file='dims.txt', status='old')
  read(u, *) ide, jde, kde, stub_p_top, stub_p00
  close(u)
  ids = 1; jds = 1; kds = 1
  ips = ids; ipe = ide; jps = jds; jpe = jde; kps = kds; kpe = kde
  allocate(grid%pb(ids:ide, kds:kde, jds:jde), grid%znu(kds:kde), &
           grid%ht(ids:ide, jds:jde), grid%dms_0(ids:ide, jds:jde), &
           grid%backg_oh(ids:ide, kds:kde, jds:jde), &
           grid%backg_h2o2(ids:ide, kds:kde, jds:jde), &
           grid%backg_no3(ids:ide, kds:kde, jds:jde))
  grid%pb = -1.; grid%backg_oh = -1.; grid%backg_h2o2 = -1.; grid%backg_no3 = -1.
  grid%znu = 0.; grid%ht = 0.
  allocate(column(kde - 1), mass(ide - 1, jde - 1))
  open(newunit=u, file='znu.f32', access='stream', form='unformatted', &
       convert='native', status='old')
  read(u) column
  close(u)
  grid%znu(kds:kde - 1) = column
  open(newunit=u, file='ht.f32', access='stream', form='unformatted', &
       convert='native', status='old')
  read(u) mass
  close(u)
  grid%ht(ids:ide - 1, jds:jde - 1) = mass
  ! convert_emiss.F:357-364
  allocate(tmp_oh(ids:ide, jds:jde, iklev), tmp_h2o2(ids:ide, jds:jde, iklev), &
           tmp_no3(ids:ide, jds:jde, iklev), tmp2(ids:ide, jds:jde), &
           tmp3(ids:ide, jds:jde, 3), gocart_lev(iklev))

#include "gocart_bg_read.inc"
#include "gocart_bg_interp.inc"
   endif

  call dump('backg_oh.f32', grid%backg_oh)
  call dump('backg_h2o2.f32', grid%backg_h2o2)
  call dump('backg_no3.f32', grid%backg_no3)
  call dump('pb.f32', grid%pb)
contains
  subroutine dump(name, field)
    character(len=*), intent(in) :: name
    real, intent(in) :: field(ids:, kds:, jds:)
    real :: out(ids:ide - 1, jds:jde - 1, kds:kde - 1)
    integer :: v, ii, jj, kk
    do kk = kds, kde - 1
      do jj = jds, jde - 1
        do ii = ids, ide - 1
          out(ii, jj, kk) = field(ii, kk, jj)
        end do
      end do
    end do
    open(newunit=v, file=name, access='stream', form='unformatted', &
         convert='native', status='replace')
    write(v) out
    close(v)
  end subroutine
end program run_gocart_bg
