! Native gfortran reads of the raw CAM table words, as MPAS-A v8.4.2
! mpas_atmphys_camrad_init.F declares and reads them (radabs_initialize
! :343-359, aer_optics_initialize :562-646, oznini :786-824). Writes every
! array in rw_mpas_cam_tables view order to raw-tables.bin (rank, bounds,
! words; the cam_capture stream layout), and the camradinit constants
! (mpas_atmphys_constants.F) to init-constants.bin. Compile as the capture is.
program cam_raw_tables
  use mpas_kind_types
  use mpas_atmphys_constants, only: cp,R_d,R_v,gravity,ep_2,stbolt,degrad
  implicit none
  integer, parameter :: r8=R8KIND
  integer, parameter :: n_u=25, n_p=10, n_tp=10, n_te=21, n_rh=7
  integer, parameter :: nspint=19, irh=8, latsiz=64, lonsiz=1
  integer, parameter :: levsiz=59, num_months=12
  real(r8), dimension(n_p,n_tp,n_u,n_te,n_rh) :: ah2onw, eh2onw, ah2ow, cn_ah2ow, cn_eh2ow, ln_ah2ow, ln_eh2ow
  real(r8) :: dummy(nspint), rh_opac(irh)
  real(r8), dimension(irh,nspint) :: ksul_opac, wsul_opac, gsul_opac, kssam_opac, wssam_opac, gssam_opac, &
    ksscm_opac, wsscm_opac, gsscm_opac, kcphil_opac, wcphil_opac, gcphil_opac
  real(r8), dimension(nspint) :: kcb, wcb, gcb, kbg, wbg, gbg, kvolc, wvolc, gvolc
  real(r8), dimension(4,nspint) :: kdst, wdst, gdst
  real(RKIND) :: pin(levsiz), lat_ozone(latsiz)
  real(RKIND) :: ozmixin(lonsiz,levsiz,latsiz,num_months)
  integer :: u, o, i, j, k, m
  open(newunit=u,file='CAM_ABS_DATA.DBL',form='UNFORMATTED',status='OLD')
  read(u) ah2onw
  read(u) eh2onw
  read(u) ah2ow
  read(u) cn_ah2ow
  read(u) cn_eh2ow
  read(u) ln_ah2ow
  read(u) ln_eh2ow
  close(u)
  open(newunit=u,file='CAM_AEROPT_DATA.DBL',form='UNFORMATTED',status='OLD')
  read(u) dummy
  read(u) rh_opac
  read(u) ksul_opac
  read(u) wsul_opac
  read(u) gsul_opac
  read(u) kssam_opac
  read(u) wssam_opac
  read(u) gssam_opac
  read(u) ksscm_opac
  read(u) wsscm_opac
  read(u) gsscm_opac
  read(u) kcphil_opac
  read(u) wcphil_opac
  read(u) gcphil_opac
  read(u) kcb
  read(u) wcb
  read(u) gcb
  read(u) kdst
  read(u) wdst
  read(u) gdst
  read(u) kbg
  read(u) wbg
  read(u) gbg
  read(u) kvolc
  read(u) wvolc
  read(u) gvolc
  close(u)
  open(newunit=u,file='OZONE_PLEV.TBL',action='READ',status='OLD')
  do k=1,levsiz
    read(u,*) pin(k)
  enddo
  close(u)
  open(newunit=u,file='OZONE_LAT.TBL',action='READ',status='OLD')
  do j=1,latsiz
    read(u,*) lat_ozone(j)
  enddo
  close(u)
  open(newunit=u,file='OZONE_DAT.TBL',action='READ',status='OLD')
  do m=1,num_months
  do j=1,latsiz
  do k=1,levsiz
  do i=1,lonsiz
    read(u,*) ozmixin(i,k,j,m)
  enddo
  enddo
  enddo
  enddo
  close(u)
  open(newunit=o,file='raw-tables.bin',form='unformatted',access='stream',status='replace')
  call w5(ah2onw); call w5(eh2onw); call w5(ah2ow); call w5(cn_ah2ow)
  call w5(cn_eh2ow); call w5(ln_ah2ow); call w5(ln_eh2ow)
  write(o) 1; write(o) 1,irh; write(o) rh_opac
  call w2(ksul_opac); call w2(wsul_opac); call w2(gsul_opac)
  call w2(kssam_opac); call w2(wssam_opac); call w2(gssam_opac)
  call w2(ksscm_opac); call w2(wsscm_opac); call w2(gsscm_opac)
  call w2(kcphil_opac); call w2(wcphil_opac); call w2(gcphil_opac)
  call w1(kcb); call w1(wcb); call w1(gcb)
  call w2(kdst); call w2(wdst); call w2(gdst)
  call w1(kbg); call w1(wbg); call w1(gbg)
  call w1(kvolc); call w1(wvolc); call w1(gvolc)
  write(o) 1; write(o) 1,levsiz; write(o) pin
  write(o) 1; write(o) 1,latsiz; write(o) lat_ozone
  write(o) 4; write(o) 1,lonsiz; write(o) 1,levsiz; write(o) 1,latsiz; write(o) 1,num_months
  write(o) ozmixin
  close(o)
  open(newunit=o,file='init-constants.bin',form='unformatted',access='stream',status='replace')
  write(o) cp,R_d,R_v,gravity,ep_2,stbolt,degrad
  close(o)
  write(*,'(a)') 'CAM_RAW_TABLES=raw-tables.bin'
contains
  subroutine w1(a)
    real(r8), intent(in) :: a(:)
    write(o) 1; write(o) 1,size(a,1); write(o) a
  end subroutine
  subroutine w2(a)
    real(r8), intent(in) :: a(:,:)
    write(o) 2; write(o) 1,size(a,1); write(o) 1,size(a,2); write(o) a
  end subroutine
  subroutine w5(a)
    real(r8), intent(in) :: a(:,:,:,:,:)
    integer :: d
    write(o) 5
    do d=1,5
      write(o) 1,size(a,d)
    enddo
    write(o) a
  end subroutine
end program
