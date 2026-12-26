! WRF's own landuse_init (phys/module_physics_init.F, extracted unedited by build.sh) on one row of columns per
! case; prints MAVAIL and THC as hex words.  Input: LANDUSE.TBL and columns.txt (n; then category, snowc, xice).
module module_wrf_error
  character(len=512) :: wrf_err_message
end module
module wrf_glue
contains
  subroutine noop(); end subroutine
end module
logical function wrf_dm_on_monitor(); wrf_dm_on_monitor=.true.; end function
subroutine wrf_debug(l,s); integer :: l; character(*) :: s; end subroutine
subroutine wrf_message(s); character(*) :: s; end subroutine
subroutine wrf_error_fatal(s); character(*) :: s; print *,'FATAL ',trim(s); stop 1; end subroutine
subroutine wrf_dm_bcast_bytes(b,n); integer :: n; type(*) :: b; end subroutine
subroutine wrf_dm_bcast_string(s,n); character(*) :: s; integer :: n; end subroutine
program drive
  use landuse_mod
  implicit none
  integer :: n,i,c,f,isice,lucats,luseas,isn,frac
  integer, parameter :: day(4)=[196,20,196,20]
  real, parameter :: lat(4)=[40.,40.,-40.,-40.]
  real, allocatable, dimension(:,:) :: lu,snowc,xice,snoalb,albedo,albbck,mavail,emiss,embck,znt,z0,thc,xland,xicem
  real :: state(7501)
  open(11,file='columns.txt'); read(11,*) n
  allocate(lu(n,1),snowc(n,1),xice(n,1))
  allocate(snoalb(n,1),albedo(n,1),albbck(n,1),mavail(n,1),emiss(n,1),embck(n,1))
  allocate(znt(n,1),z0(n,1),thc(n,1),xland(n,1),xicem(n,1))
  do i=1,n; read(11,*) lu(i,1),snowc(i,1),xice(i,1); end do
  snoalb=0.6
  do f=0,1
    do c=1,4
      frac=f; state=0.; isice=15; lucats=0; luseas=0; isn=0
      call landuse_init(lu,snowc,albedo,albbck,snoalb,mavail,emiss,embck,znt,z0,thc,xland,xice,xicem, &
        day(c),lat(c),17,'MODIFIED_IGBP_MODIS_NOAH',isice,lucats,luseas,isn,frac,state,.true.,.false., &
        1,n+1,1,2,1,2, 1,n,1,1,1,2, 1,n,1,1,1,2)
      do i=1,n; write(*,'(5(I0,1X),2(Z8.8,1X))') frac,day(c),nint(lat(c)),i,nint(lu(i,1)), &
        transfer(mavail(i,1),1),transfer(thc(i,1),1); end do
    end do
  end do
end program
