! WRF / WRFPLUS oracle driver: sixth_order_diffusion (WRF's nonlinear
! routine, dyn_em/module_big_step_utilities_em.F, specified domain) and
! WRFPLUS's G_ and A_SIXTH_ORDER_DIFFUSION (wrftladj/
! module_big_step_utilities_em_tl.F / _ad.F) on one input record.  The
! three routines are word-identical in WRF/WRFPLUS 4.7.1 and 4.8.1.
! Built against WRFPLUS's libwrflib.a (configure wrfplus, real*8, -O0
! -ffp-contract=off) by tools/wrfplus_oracle/build.sh; driven by
! tools/wrfplus_oracle/fixture.py (subcommand sixth).
!
! Input (stream, native int32 / binary64): nx, ny, nz, stagger (1 u,
! 2 v, 3 w, 4 m), diff_6th_opt, diff_6th_slopeopt; dt, diff_6th_factor,
! diff_6th_thresh, rdx, rdy; on (-3:nx+5, 1:nz+1, -3:ny+5) field, the
! starting tendency, the field's tangent, the tendency's adjoint seed,
! phb; on (-3:nx+5, -3:ny+5) mut, its tangent, msfu, msfv, msft (the x
! and y factors of a conformal grid); on 1:nz+1 c1, c2.
! Output (stream): WRF's tendency; WRFPLUS's TL tendency and its tangent;
! WRFPLUS's AD field and mut adjoints and the tendency's adjoint after.
program wrfplus_sixth
  use module_configure, only : grid_config_rec_type
  use module_big_step_utilities_em, only : sixth_order_diffusion
  use g_module_big_step_utilities_em, only : g_sixth_order_diffusion
  use a_module_big_step_utilities_em, only : a_sixth_order_diffusion
  implicit none
  integer :: nx, ny, nz, iu, hdr(6), stag, opt
  integer :: ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme
  real :: sc(5), dt, factor, rdx, rdy
  type(grid_config_rec_type) :: cf
  real, allocatable, dimension(:,:,:) :: f, t0, fd, ta, phb, ph, tnl, ttl, tdl, fa, taa
  real, allocatable, dimension(:,:) :: mut, mutd, msfu, msfv, msft, muta
  real, allocatable, dimension(:) :: c1, c2
  character(len=1) :: name
  character(len=512) :: fin, fout

  call get_command_argument(1, fin)
  call get_command_argument(2, fout)
  open(newunit=iu, file=trim(fin), access='stream', form='unformatted', status='old')
  read(iu) hdr
  nx = hdr(1); ny = hdr(2); nz = hdr(3); stag = hdr(4); opt = hdr(5)
  read(iu) sc
  dt = sc(1); factor = sc(2); rdx = sc(4); rdy = sc(5)
  ids = 1; ide = nx + 1; jds = 1; jde = ny + 1; kds = 1; kde = nz + 1
  ims = -3; ime = nx + 5; jms = -3; jme = ny + 5; kms = 1; kme = nz + 1
  call a3(f); call a3(t0); call a3(fd); call a3(ta); call a3(phb)
  call a2(mut); call a2(mutd); call a2(msfu); call a2(msfv); call a2(msft)
  allocate(c1(kms:kme), c2(kms:kme))
  read(iu) c1, c2
  close(iu)
  name = 'm'
  if (stag == 1) name = 'u'
  if (stag == 2) name = 'v'
  if (stag == 3) name = 'w'

  cf%specified = .true.; cf%nested = .false.
  cf%open_xs = .false.; cf%open_xe = .false.; cf%open_ys = .false.; cf%open_ye = .false.
  cf%diff_6th_slopeopt = hdr(6); cf%diff_6th_thresh = sc(3)
  allocate(ph, tnl, ttl, tdl, fa, taa, mold=f)
  allocate(muta, mold=mut)
  ph = 0
  tnl = t0
  call sixth_order_diffusion(name, f, tnl, mut, dt, cf, c1, c2, opt, factor, phb, ph, &
       rdx, rdy, msft, msft, msfu, msfu, msfv, msfv, &
       ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
       ids, ide, jds, jde, kds, kde)
  ttl = t0; tdl = 0
  call g_sixth_order_diffusion(name, f, fd, ttl, tdl, mut, mutd, dt, cf, opt, factor, &
       ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
       ids, ide, jds, jde, kds, kde)
  fa = 0; muta = 0; taa = ta
  call a_sixth_order_diffusion(name, f, fa, t0, taa, mut, muta, dt, cf, opt, factor, &
       ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
       ids, ide, jds, jde, kds, kde)

  open(newunit=iu, file=trim(fout), access='stream', form='unformatted', status='replace')
  write(iu) tnl, ttl, tdl, fa, muta, taa
  close(iu)

contains

  subroutine a3(x)
    real, allocatable, intent(out) :: x(:,:,:)
    allocate(x(ims:ime, kms:kme, jms:jme))
    read(iu) x
  end subroutine a3

  subroutine a2(x)
    real, allocatable, intent(out) :: x(:,:)
    allocate(x(ims:ime, jms:jme))
    read(iu) x
  end subroutine a2

end program wrfplus_sixth
