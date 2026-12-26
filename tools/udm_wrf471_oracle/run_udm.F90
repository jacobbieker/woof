! Standalone UDM (mp_physics = 27) native driver for the generation arms.
!
! Calls the public `udm` entry of phys/module_mp_udm.F exactly as
! module_microphysics_driver.F (WRF 4.8.1 :2807-2845) does, with WRF's own
! module_model_constants, after `udminit` and the three udm_funct_*_setup
! calls module_physics_init.F (4.8.1 :4811-4814) makes. The columns are the
! i dimension (ims=its=1 .. ime=ite=ncol), j is one row, k is 1..nz.
!
! usage: run_udm INPUT
!
! INPUT is the WDM7 column fixture layout (tools/wdm7_wrf461_oracle/
! oracle_io.py): int32 ncol, nz, nsteps, unused, itimestep0; float32 delt,
! ccn0; 15 float32 (ncol, nz) arrays th qv qc qr qi qs qg qh nn nc nr den pii
! p delz; five float32 (ncol) arrays xland rain snow graupel hail. xice is 0.
! The words are read from the module's own boundary captures
! (instrument_driver.py, MISC_UDM_DRIVER_CAPTURE_DIR); this program writes
! nothing itself. has_reqc/i/s are 0: native radius coupling passes an
! unassigned den1d (WRF 4.7.1 module_mp_udm.F:411) and replay refuses it.
program run_udm
  use module_mp_udm
  use module_model_constants, only: g, cp, cpv, r_d, r_v, svpt0, ep_1, ep_2, &
       epsilon, xls, xlv, xlf, rhoair0, rhowater, rhosnow, cliq, cice, psat
  implicit none
  character(len=1024) :: inpath
  integer :: ncol, nz, nsteps, unused, itimestep0, step, iu
  integer :: ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme
  integer :: its, ite, jts, jte, kts, kte
  real :: delt, ccn0
  real, allocatable, dimension(:,:,:) :: th, qv, qc, qr, qi, qs, qg, qh
  real, allocatable, dimension(:,:,:) :: nn, nc, nr, den, pii, p, delz
  real, allocatable, dimension(:,:,:) :: re_cloud, re_ice, re_snow, refl
  real, allocatable, dimension(:,:) :: xland, xice, rain, rainncv, snow, snowncv
  real, allocatable, dimension(:,:) :: graupel, graupelncv, hail, hailncv, sr
  logical :: diagflag

  if (command_argument_count() /= 1) then
    write(*,*) 'usage: run_udm INPUT'
    error stop 2
  end if
  call get_command_argument(1, inpath)
  if (kind(1.0) /= 4 .or. digits(1.0) /= 24) error stop 3

  open(newunit=iu, file=trim(inpath), access='stream', form='unformatted', &
       status='old', convert='little_endian')
  read(iu) ncol, nz, nsteps, unused, itimestep0
  read(iu) delt, ccn0
  ids = 1; ide = ncol; jds = 1; jde = 1; kds = 1; kde = nz
  ims = ids; ime = ide; jms = jds; jme = jde; kms = kds; kme = kde
  its = ids; ite = ide; jts = jds; jte = jde; kts = kds; kte = kde
  allocate(th(ncol,nz,1), qv(ncol,nz,1), qc(ncol,nz,1), qr(ncol,nz,1))
  allocate(qi(ncol,nz,1), qs(ncol,nz,1), qg(ncol,nz,1), qh(ncol,nz,1))
  allocate(nn(ncol,nz,1), nc(ncol,nz,1), nr(ncol,nz,1), den(ncol,nz,1))
  allocate(pii(ncol,nz,1), p(ncol,nz,1), delz(ncol,nz,1))
  allocate(re_cloud(ncol,nz,1), re_ice(ncol,nz,1), re_snow(ncol,nz,1), refl(ncol,nz,1))
  allocate(xland(ncol,1), xice(ncol,1), rain(ncol,1), rainncv(ncol,1))
  allocate(snow(ncol,1), snowncv(ncol,1), graupel(ncol,1), graupelncv(ncol,1))
  allocate(hail(ncol,1), hailncv(ncol,1), sr(ncol,1))
  read(iu) th, qv, qc, qr, qi, qs, qg, qh, nn, nc, nr, den, pii, p, delz
  read(iu) xland, rain, snow, graupel, hail
  close(iu)
  xice = 0.; rainncv = 0.; snowncv = 0.; graupelncv = 0.; hailncv = 0.; sr = 0.
  re_cloud = 0.; re_ice = 0.; re_snow = 0.; refl = 0.
  diagflag = .true.

  call udminit(rhoair0, rhowater, rhosnow, cliq, cpv, ccn0, .true.)
  call udm_funct_shape_setup
  call udm_funct_svp_setup
  call udm_funct_lb2017_setup

  do step = 1, nsteps
    call udm(th=th, q=qv, qc=qc, qr=qr, qi=qi, qs=qs, qg=qg, qh=qh,          &
             nn=nn, nc=nc, nr=nr, den=den, pii=pii, p=p, delz=delz,          &
             delt=delt, g=g, cpd=cp, cpv=cpv, ccn0=ccn0,                     &
             rd=r_d, rv=r_v, t0c=svpt0, ep1=ep_1, ep2=ep_2, qmin=epsilon,    &
             xls=xls, xlv0=xlv, xlf0=xlf, den0=rhoair0, denr=rhowater,       &
             cliq=cliq, cice=cice, psat=psat, xland=xland, xice=xice,        &
             rain=rain, rainncv=rainncv, snow=snow, snowncv=snowncv, sr=sr,  &
             refl_10cm=refl, diagflag=diagflag, do_radar_ref=1,              &
             graupel=graupel, graupelncv=graupelncv,                         &
             hail=hail, hailncv=hailncv,                                     &
             itimestep=itimestep0 + step - 1,                                &
             has_reqc=0, has_reqi=0, has_reqs=0,                             &
             re_cloud=re_cloud, re_ice=re_ice, re_snow=re_snow,              &
             ids=ids, ide=ide, jds=jds, jde=jde, kds=kds, kde=kde,           &
             ims=ims, ime=ime, jms=jms, jme=jme, kms=kms, kme=kme,           &
             its=its, ite=ite, jts=jts, jte=jte, kts=kts, kte=kte)
  end do
end program run_udm
