! Drives WRF v4.8.1's byte-unmodified turbulence_diagnostics (phys/module_diag_afwa.F, the routines after the
! driver, and phys/module_diag_functions.F) on the columns of columns.bin (written by make_columns.py) and writes
! AFWA_TURB and the low-level turbulence index.  One column is one WRF column (i = column, j = 1).
!
! The driver's glue is its own text (module_diag_afwa.F:257-275 and 687-716): ptot is the total pressure,
! zagl = z - ht, and the layer bounds are the hard-coded afwa_tlyrbot / afwa_tlyrtop.  Memory level kme = nz + 1
! holds zeros, as WRF's mass arrays do above the top mass level.
!
!   run_turb columns.bin oracle.bin
! oracle.bin: float32 turb (nc, 7) in Fortran order (C (7, nc)), then llturb, llturblgt, llturbmdt, llturbsvr (nc).
program run_turb
  use module_diag_afwa_cut
  implicit none
  integer :: nc, nz, i, k, unit_in, unit_out
  integer :: ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe
  real, allocatable :: uu(:,:), vv(:,:), tt(:,:), pp(:,:), zz(:,:), a11(:,:), a22(:,:), a12(:,:), ht(:)
  real, allocatable :: u_phy(:,:,:), v_phy(:,:,:), t_phy(:,:,:), ptot(:,:,:), zagl(:,:,:)
  real, allocatable :: defor11(:,:,:), defor12(:,:,:), defor22(:,:,:), turb(:,:,:)
  real, allocatable :: llturb(:,:), llturblgt(:,:), llturbmdt(:,:), llturbsvr(:,:)
  real :: tlyrbot(7), tlyrtop(7)
  character(len=512) :: infile, outfile
  call get_command_argument(1, infile)
  call get_command_argument(2, outfile)
  open(newunit=unit_in, file=trim(infile), access='stream', form='unformatted', status='old')
  read(unit_in) nc, nz
  allocate(uu(nc,nz), vv(nc,nz), tt(nc,nz), pp(nc,nz), zz(nc,nz), a11(nc,nz), a22(nc,nz), a12(nc,nz), ht(nc))
  read(unit_in) uu, vv, tt, pp, zz, a11, a22, a12, ht
  close(unit_in)
  kme = nz + 1; kde = nz + 1
  ids = 1; ide = nc + 1; jds = 1; jde = 2; kds = 1
  ims = 1; ime = nc; jms = 1; jme = 1; kms = 1
  ips = 1; ipe = nc; jps = 1; jpe = 1; kps = 1; kpe = nz
  allocate(u_phy(nc,kme,1), v_phy(nc,kme,1), t_phy(nc,kme,1), ptot(nc,kme,1), zagl(nc,kme,1))
  allocate(defor11(nc,kme,1), defor12(nc,kme,1), defor22(nc,kme,1), turb(nc,7,1))
  allocate(llturb(nc,1), llturblgt(nc,1), llturbmdt(nc,1), llturbsvr(nc,1))
  u_phy = 0.; v_phy = 0.; t_phy = 0.; ptot = 0.; zagl = 0.; defor11 = 0.; defor12 = 0.; defor22 = 0.
  do i = 1, nc
    do k = 1, nz
      u_phy(i,k,1) = uu(i,k); v_phy(i,k,1) = vv(i,k); t_phy(i,k,1) = tt(i,k); ptot(i,k,1) = pp(i,k)
      zagl(i,k,1) = zz(i,k) - ht(i)
      defor11(i,k,1) = a11(i,k); defor22(i,k,1) = a22(i,k); defor12(i,k,1) = a12(i,k)
    end do
    zagl(i,kme,1) = 0. - ht(i)
  end do
  tlyrbot = (/ 1500., 3000., 4600., 6100., 7600., 9100., 10700. /)
  tlyrtop = (/ 3000., 4600., 6100., 7600., 9100., 10700., 12700. /)
  call turbulence_diagnostics ( u_phy, v_phy, t_phy, ptot, zagl, defor11, defor12, defor22, &
                                turb, llturb, llturblgt, llturbmdt, llturbsvr, 7, tlyrbot, tlyrtop, &
                                ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                                ips, ipe, jps, jpe, kps, kpe )
  open(newunit=unit_out, file=trim(outfile), access='stream', form='unformatted', status='replace')
  write(unit_out) turb(:,:,1), llturb(:,1), llturblgt(:,1), llturbmdt(:,1), llturbsvr(:,1)
  close(unit_out)
end program run_turb
