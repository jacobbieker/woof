! WOOF-OPTIN: gsi_lightning
! Oracle driver for GSI's read_Lightning2cld + convert_lghtn2ref (gsdcloud,
! LGPL-3.0), both compiled UNCHANGED from the caller's GSI tree by build.sh.
!
!   run_convert CASE_DIR
!
! reads CASE_DIR/input.bin (stream, little-endian):
!   int32  nlon, nlat, nsig, numlight, istart, jstart
!   real8  ref_mos_3d(nlon, nlat, nsig)      (Fortran order)
!   real4  h_bk(nlon, nlat, nsig)
!   real8  light_in(3, numlight)             (x index, y index, strokes)
! writes the reports to a sequential unformatted file in read_lightning_grid's
! layout (obstype, isis, nreal, nchanl, then light_in), calls
! read_Lightning2cld on it with lightning = -9999 (gsdcloudanalysis.F90:367),
! then convert_lghtn2ref ONCE (its newlvlAll is SAVEd and rescaled per call),
! and writes CASE_DIR/output.bin:
!   real4  lightning(nlon, nlat)
!   real8  ref_mos_3d(nlon, nlat, nsig)
program run_convert
  use gsd_kinds, only: r_kind, r_single, i_kind
  implicit none
  character(len=4096) :: dir
  integer(i_kind) :: nlon, nlat, nsig, numlight, istart, jstart
  real(r_kind), allocatable :: ref(:,:,:), light_in(:,:)
  real(r_single), allocatable :: hbk(:,:,:), lightning(:,:)
  character(10) :: obstype
  character(20) :: isis
  integer(i_kind) :: nreal, nchanl
  integer :: u

  call get_command_argument(1, dir)
  open(newunit=u, file=trim(dir)//'/input.bin', access='stream', form='unformatted', status='old')
  read(u) nlon, nlat, nsig, numlight, istart, jstart
  allocate(ref(nlon, nlat, nsig), hbk(nlon, nlat, nsig), light_in(3, max(numlight, 1)))
  allocate(lightning(nlon, nlat))
  read(u) ref
  read(u) hbk
  if (numlight > 0) read(u) light_in(:, 1:numlight)
  close(u)

  obstype = 'lghtn'
  isis = 'lghtn'
  nreal = 3
  nchanl = 0
  open(newunit=u, file=trim(dir)//'/lghtn.seq', form='unformatted', status='replace')
  write(u) obstype, isis, nreal, nchanl
  write(u) light_in(:, 1:numlight)
  close(u)

  lightning = -9999.0_r_kind
  open(newunit=u, file=trim(dir)//'/lghtn.seq', form='unformatted', status='old')
  call read_Lightning2cld(0, u, istart, jstart, nlon, nlat, numlight, lightning)
  close(u, status='delete')

  call convert_lghtn2ref(0, nlon, nlat, nsig, ref, lightning, hbk)

  open(newunit=u, file=trim(dir)//'/output.bin', access='stream', form='unformatted', status='replace')
  write(u) lightning
  write(u) ref
  close(u)
end program run_convert
