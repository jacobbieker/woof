! WRFPLUS 4.7.1 oracle driver: the simplified cumulus scheme
! (cu_physics = 98; wrftladj/module_cu_du.F DUCU, _tl.F DUCU_D, _ad.F
! DUCU_B), called as the cumulus driver does (ktau = stepcu = 1, XLV the
! geometry's xlv = xlv0).  Built against WRFPLUS's libwrflib.a by
! tools/wrfplus_oracle/build.sh; driven by tools/wrfplus_oracle/fixture.py.
!
! Mode 1: DUCU_D (the TL; its base outputs come with it) then DUCU_B on the
! same base, with the seeded adjoints of rthcuten and rqvcuten.  Mode 2:
! the nonlinear DUCU on the base only.  Tile: its = 1 .. nx, jts = 1 .. ny,
! kts = 1 .. nz, ids = 1, ide = nx+1: DUCU runs the columns
! i = max(ids+1, its) .. min(ide-2, ite) = 2 .. nx-1 (Fortran), j likewise.
!
! Input (stream, native binary64/int32): mode, nx, ny, nz, 0 ... (10
! int32); dt, dx, cp, rd, rv, g, xlv, ep2, svp1, svp2, svp3, svpt0; on
! (0:nx+2, 1:nz+1, 0:ny+2) th, thd, t, td, qv, qvd, p, pd, rho, rhod, z, zd,
! dz8w, dz8wd and the rthcuten, rqvcuten adjoint seeds.
! Output (stream): mode 1 the base rthcuten, rqvcuten, the TL rthcuten,
! rqvcuten, the AD th, t, qv, p, rho, z, dz8w (3-D); mode 2 the base
! rthcuten, rqvcuten.  Outside DUCU's columns the outputs are zero.
program wrfplus_ducu
  use module_cu_du, only : ducu
  use g_module_cu_du, only : ducu_d
  use a_module_cu_du, only : ducu_b
  implicit none
  integer :: mode, nx, ny, nz, iu, hdr(10)
  integer :: ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme
  integer :: its, ite, jts, jte, kts, kte
  real :: dt, dx, cp, rd, rv, g, xlv, ep2, svp1, svp2, svp3, svpt0
  real, allocatable, dimension(:,:,:) :: th, thd, t, td, qv, qvd, p, pd, rho, rhod, &
       z, zd, dz8w, dz8wd, u, vv, w, pii, w0avg, rth, rthd, rqv, rqvd, rthb, rqvb, &
       thb, tb, qvb, pb, rhob, zb, dzb
  real, allocatable, dimension(:,:) :: raincv, raincvd, raincvb, pratec, pratecd, &
       pratecb, nca, cutop, cubot
  logical, allocatable, dimension(:,:) :: cuact
  character(len=512) :: fin, fout

  call get_command_argument(1, fin)
  call get_command_argument(2, fout)
  open(newunit=iu, file=trim(fin), access='stream', form='unformatted', status='old')
  read(iu) hdr
  mode = hdr(1); nx = hdr(2); ny = hdr(3); nz = hdr(4)
  read(iu) dt, dx, cp, rd, rv, g, xlv, ep2, svp1, svp2, svp3, svpt0
  ids = 1; ide = nx + 1; jds = 1; jde = ny + 1; kds = 1; kde = nz + 1
  ims = 0; ime = nx + 2; jms = 0; jme = ny + 2; kms = 1; kme = nz + 1
  its = 1; ite = nx; jts = 1; jte = ny; kts = 1; kte = nz
  allocate(th(ims:ime,kms:kme,jms:jme))
  allocate(thd, t, td, qv, qvd, p, pd, rho, rhod, z, zd, dz8w, dz8wd, u, vv, w, pii, &
       w0avg, rth, rthd, rqv, rqvd, rthb, rqvb, thb, tb, qvb, pb, rhob, zb, dzb, mold=th)
  allocate(raincv(ims:ime,jms:jme))
  allocate(raincvd, raincvb, pratec, pratecd, pratecb, nca, cutop, cubot, mold=raincv)
  allocate(cuact(ims:ime,jms:jme))
  read(iu) th, thd, t, td, qv, qvd, p, pd, rho, rhod, z, zd, dz8w, dz8wd
  read(iu) rthb, rqvb
  close(iu)
  u = 0; vv = 0; w = 0; pii = 1; w0avg = 0
  rth = 0; rthd = 0; rqv = 0; rqvd = 0; thb = 0; tb = 0; qvb = 0; pb = 0; rhob = 0
  zb = 0; dzb = 0
  raincv = 0; raincvd = 0; raincvb = 0; pratec = 0; pratecd = 0; pratecb = 0
  nca = 0; cutop = 0; cubot = 0; cuact = .true.

  open(newunit=iu, file=trim(fout), access='stream', form='unformatted', status='replace')
  select case (mode)
  case (1)
    call ducu_d(ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
         its, ite, jts, jte, kts, kte, dt, 1, dx, rho, rhod, raincv, raincvd, nca, &
         pratec, pratecd, u, vv, th, thd, t, td, w, dz8w, dz8wd, z, zd, p, pd, pii, &
         w0avg, cp, rd, rv, g, xlv, ep2, svp1, svp2, svp3, svpt0, 1, cuact, .false., &
         cutop, cubot, qv, qvd, rth, rthd, rqv, rqvd)
    write(iu) rth, rqv
    write(iu) rthd, rqvd
    rth = 0; rqv = 0; raincv = 0; pratec = 0
    call ducu_b(ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
         its, ite, jts, jte, kts, kte, dt, 1, dx, rho, rhob, raincv, raincvb, nca, &
         pratec, pratecb, u, vv, th, thb, t, tb, w, dz8w, dzb, z, zb, p, pb, pii, &
         w0avg, cp, rd, rv, g, xlv, ep2, svp1, svp2, svp3, svpt0, 1, cuact, .false., &
         cutop, cubot, qv, qvb, rth, rthb, rqv, rqvb)
    write(iu) thb, tb, qvb, pb, rhob, zb, dzb
  case (2)
    call ducu(ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
         its, ite, jts, jte, kts, kte, dt, 1, dx, rho, raincv, nca, pratec, u, vv, th, &
         t, w, dz8w, z, p, pii, w0avg, cp, rd, rv, g, xlv, ep2, svp1, svp2, svp3, &
         svpt0, 1, cuact, .false., cutop, cubot, qv, rth, rqv)
    write(iu) rth, rqv
  end select
  close(iu)
end program wrfplus_ducu
