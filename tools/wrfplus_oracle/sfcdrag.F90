! WRFPLUS 4.7.1 oracle driver: surface drag (bl_pbl_physics = 98)
! (wrftladj/module_bl_surface_drag.F SURFACE_DRAG, _tl.F G_SURFACE_DRAG,
! _ad.F SURFACE_DRAG_B).  Built against WRFPLUS's libwrflib.a by
! tools/wrfplus_oracle/build.sh; driven by tools/wrfplus_oracle/fixture.py.
!
! Mode 1: G_SURFACE_DRAG (the TL; its base outputs come with it) then
! SURFACE_DRAG_B on the same base, with the seeded adjoints of rublten and
! rvblten.  Mode 2: the nonlinear SURFACE_DRAG on the base only.  The
! routine accumulates into rublten/rvblten (the PBL driver zeroes them
! first), so both start at zero here.  The tile is the whole mass domain:
! its = 1 .. nx, jts = 1 .. ny, kts = 1 .. nz, ids = 1, ide = nx+1 (so the
! u pass runs i = 1..nx, j = 1..ny and the v pass the same).
!
! Input (stream, native binary64/int32): mode, nx, ny, nz, 0 ... (10
! int32); on (0:nx+2, 1:nz+1, 0:ny+2) u_phy, u_phyd, v_phy, v_phyd, z, zd,
! the rublten and rvblten adjoint seeds; on (0:nx+2, 0:ny+2) xland (the
! first column/row halo words i = 0, j = 0 filled by the fixture) and ht.
! Output (stream): mode 1 the base rublten, rvblten, the TL rublten,
! rvblten, the AD u_phy, v_phy, z (3-D); mode 2 the base rublten, rvblten.
program wrfplus_sfcdrag
  use module_bl_surface_drag, only : surface_drag
  use g_module_bl_surface_drag, only : g_surface_drag
  use a_module_bl_surface_drag, only : surface_drag_b
  implicit none
  integer :: mode, nx, ny, nz, iu, hdr(10)
  integer :: ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme
  integer :: its, ite, jts, jte, kts, kte
  real, allocatable, dimension(:,:,:) :: u, ud, v, vd, z, zd, ru, rud, rv, rvd, &
       rub, rvb, ub, vb, zb
  real, allocatable, dimension(:,:) :: xland, ht
  integer, allocatable, dimension(:,:) :: kpbl2d
  character(len=512) :: fin, fout

  call get_command_argument(1, fin)
  call get_command_argument(2, fout)
  open(newunit=iu, file=trim(fin), access='stream', form='unformatted', status='old')
  read(iu) hdr
  mode = hdr(1); nx = hdr(2); ny = hdr(3); nz = hdr(4)
  ids = 1; ide = nx + 1; jds = 1; jde = ny + 1; kds = 1; kde = nz + 1
  ims = 0; ime = nx + 2; jms = 0; jme = ny + 2; kms = 1; kme = nz + 1
  its = 1; ite = nx; jts = 1; jte = ny; kts = 1; kte = nz
  allocate(u(ims:ime,kms:kme,jms:jme))
  allocate(ud, v, vd, z, zd, ru, rud, rv, rvd, rub, rvb, ub, vb, zb, mold=u)
  allocate(xland(ims:ime,jms:jme), ht(ims:ime,jms:jme), kpbl2d(ims:ime,jms:jme))
  read(iu) u, ud, v, vd, z, zd, rub, rvb
  read(iu) xland, ht
  close(iu)
  ru = 0; rv = 0; rud = 0; rvd = 0; ub = 0; vb = 0; zb = 0; kpbl2d = 0

  open(newunit=iu, file=trim(fout), access='stream', form='unformatted', status='replace')
  select case (mode)
  case (1)
    call g_surface_drag(ru, rud, rv, rvd, u, ud, v, vd, xland, z, zd, ht, kpbl2d, &
         ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
         its, ite, jts, jte, kts, kte)
    write(iu) ru, rv
    write(iu) rud, rvd
    ru = 0; rv = 0
    call surface_drag_b(ru, rub, rv, rvb, u, ub, v, vb, xland, z, zb, ht, kpbl2d, &
         ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
         its, ite, jts, jte, kts, kte)
    write(iu) ub, vb, zb
  case (2)
    call surface_drag(ru, rv, u, v, xland, z, ht, kpbl2d, &
         ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
         its, ite, jts, jte, kts, kte)
    write(iu) ru, rv
  end select
  close(iu)
end program wrfplus_sfcdrag
