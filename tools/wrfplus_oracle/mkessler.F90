! WRFPLUS 4.7.1 oracle driver: the Kessler warm-rain scheme
! (wrftladj/module_mp_mkessler.F, _tl.F, _ad.F).  Built against
! WRFPLUS's libwrflib.a by tools/wrfplus_oracle/build.sh; driven by
! tools/wrfplus_oracle/fixture.py.
!
! Mode 1: G_MKESSLER (the TL; its base outputs come with it) then
! A_MKESSLER on the same base, with the seeded output adjoints of
! t, qv, qc, qr and rainncv (rainncv enters through rainncvb; rainncb, the
! adjoint of the accumulated rainnc, is zero).  Mode 2: the nonlinear
! MKESSLER on the base only (the fixture differences it).
!
! Input (stream, native binary64/int32): mode, nx, ny, nz, sz, 0, 0, 0, 0,
! 0; dt, xlv, cp, ep2, svp1, svp2, svp3, svpt0, rhowater; on
! (0:nx+2, 1:nz+1, 0:ny+2) t, td, qv, qvd, qc, qcd, qr, qrd, rho, rhod, p,
! pd, pii, piid, z, dz8w and the output adjoints of t, qv, qc, qr; on
! (0:nx+2, 0:ny+2) the rainncv adjoint.  Tile: its = 1+sz .. nx-sz,
! jts = 1+sz .. ny-sz, kts = 1 .. nz (kte = nz).
! Output (stream): mode 1 the base t, qv, qc, qr (3-D), rainncv (2-D), the
! TL t, qv, qc, qr, rainncv, the AD t, qv, qc, qr, rho, p, pii (3-D) and
! the per-column nfall (2-D, real); mode 2 the base t, qv, qc, qr, rainncv.
program wrfplus_mkessler
  use module_mp_mkessler, only : mkessler, smallstep
  use g_module_mp_mkessler, only : g_mkessler
  use a_module_mp_mkessler, only : a_mkessler
  implicit none
  integer :: mode, nx, ny, nz, sz, iu, hdr(10), i, j, k, nfall
  integer :: ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme
  integer :: its, ite, jts, jte, kts, kte
  real :: dt, xlv, cp, ep2, svp1, svp2, svp3, svpt0, rhowater, maxcr, dtleft
  real, allocatable, dimension(:,:,:) :: t, td, qv, qvd, qc, qcd, qr, qrd, rho, rhod, &
       p, pd, pii, piid, z, dz8w, t0, qv0, qc0, qr0, tb, qvb, qcb, qrb, rhob, pb, piib
  real, allocatable, dimension(:,:) :: rnc, rncd, rncv, rncvd, rncb, rncvb, nf
  real, dimension(:), allocatable :: rdzk, rdzw, rhok, qr1d
  character(len=512) :: fin, fout

  call get_command_argument(1, fin)
  call get_command_argument(2, fout)
  open(newunit=iu, file=trim(fin), access='stream', form='unformatted', status='old')
  read(iu) hdr
  mode = hdr(1); nx = hdr(2); ny = hdr(3); nz = hdr(4); sz = hdr(5)
  read(iu) dt, xlv, cp, ep2, svp1, svp2, svp3, svpt0, rhowater
  ids = 1; ide = nx + 1; jds = 1; jde = ny + 1; kds = 1; kde = nz + 1
  ims = 0; ime = nx + 2; jms = 0; jme = ny + 2; kms = 1; kme = nz + 1
  its = 1 + sz; ite = nx - sz; jts = 1 + sz; jte = ny - sz; kts = 1; kte = nz
  allocate(t(ims:ime,kms:kme,jms:jme))
  allocate(td, qv, qvd, qc, qcd, qr, qrd, rho, rhod, p, pd, pii, piid, z, dz8w, mold=t)
  allocate(tb, qvb, qcb, qrb, rhob, pb, piib, t0, qv0, qc0, qr0, mold=t)
  allocate(rnc(ims:ime,jms:jme))
  allocate(rncd, rncv, rncvd, rncb, rncvb, nf, mold=rnc)
  read(iu) t, td, qv, qvd, qc, qcd, qr, qrd, rho, rhod, p, pd, pii, piid, z, dz8w
  read(iu) tb, qvb, qcb, qrb
  read(iu) rncvb
  close(iu)
  t0 = t; qv0 = qv; qc0 = qc; qr0 = qr
  rnc = 0; rncd = 0; rncv = 0; rncvd = 0; rncb = 0; nf = 0

  open(newunit=iu, file=trim(fout), access='stream', form='unformatted', status='replace')
  select case (mode)
  case (1)
    ! the per-column substep count (SMALLSTEP on the base, as the routines do)
    allocate(rdzk(kts:kte), rdzw(kts:kte), rhok(kts:kte), qr1d(kts:kte))
    do j = jts, jte
      do i = its, ite
        rdzk = 0; rdzw = 0
        do k = 1, kte - 1
          rdzk(k) = 1. / (z(i,k+1,j) - z(i,k,j))
        end do
        rdzk(kte) = 1. / (z(i,kte,j) - z(i,kte-1,j))
        do k = 1, kte
          qr1d(k) = qr0(i,k,j); rhok(k) = rho(i,k,j); rdzw(k) = 1. / dz8w(i,k,j)
        end do
        dtleft = dt; maxcr = 0.75
        call smallstep(qr1d, rdzk, rdzw, rhok, maxcr, dtleft, nfall, kts, kte)
        nf(i,j) = nfall
      end do
    end do
    call g_mkessler(t, td, qv, qvd, qc, qcd, qr, qrd, rho, rhod, p, pd, pii, piid, dt, z, &
         xlv, cp, ep2, svp1, svp2, svp3, svpt0, rhowater, dz8w, rnc, rncd, rncv, rncvd, &
         ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
         its, ite, jts, jte, kts, kte)
    write(iu) t, qv, qc, qr, rncv
    write(iu) td, qvd, qcd, qrd, rncvd
    rnc = 0; rncv = 0; rhob = 0; pb = 0; piib = 0
    call a_mkessler(t0, tb, qv0, qvb, qc0, qcb, qr0, qrb, rho, rhob, p, pb, pii, piib, dt, &
         z, xlv, cp, ep2, svp1, svp2, svp3, svpt0, rhowater, dz8w, rnc, rncb, rncv, rncvb, &
         ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
         its, ite, jts, jte, kts, kte)
    write(iu) tb, qvb, qcb, qrb, rhob, pb, piib
    write(iu) nf
  case (2)
    call mkessler(t, qv, qc, qr, rho, p, pii, dt, z, xlv, cp, ep2, svp1, svp2, svp3, &
         svpt0, rhowater, dz8w, rnc, rncv, ids, ide, jds, jde, kds, kde, ims, ime, jms, &
         jme, kms, kme, its, ite, jts, jte, kts, kte)
    write(iu) t, qv, qc, qr, rncv
  end select
  close(iu)
end program wrfplus_mkessler
