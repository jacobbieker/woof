! SPDX-License-Identifier: Apache-2.0
! Oracle driver for woof.hex.flood.diffusive_wave: calls diffnw of the pinned
! t-route diffusive.f90 (NOAA-OWP/t-route 12a8eae0cdfed437143c590659fa7077605a5e70,
! Apache-2.0) once per coupling step, chaining each step's recorded discharge
! into the next step's iniq.  Reads and writes binary64/int32 streams written
! by gen_cases.py; contains no upstream code.
program run_diffusive_wave
  use diffusive, only: diffnw
  implicit none
  integer :: nrch, mxncomp, nsteps, frnw_col, step, u_in, u_out
  integer, allocatable :: frnw(:,:), size_bathy(:,:), usgs_da_reach(:)
  double precision :: timestep_ar(10), para_ar(11)
  double precision, allocatable :: z(:,:), bo(:,:), traps(:,:), tw(:,:), twcc(:,:)
  double precision, allocatable :: mann(:,:), manncc(:,:), so(:,:), dx(:,:), rdx(:,:)
  double precision, allocatable :: iniq(:,:), z_thalweg(:,:)
  double precision, allocatable :: qlat(:,:,:), ubcd(:,:), dbcd(:), qtrib(:,:), usgs_da(:,:)
  double precision, allocatable :: crosswalk(:,:), x_bathy(:,:,:), z_bathy(:,:,:), mann_bathy(:,:,:)
  double precision, allocatable :: q_ev(:,:,:), elv_ev(:,:,:), depth_ev(:,:,:)
  character(len=4096) :: in_path, out_path

  call get_command_argument(1, in_path)
  call get_command_argument(2, out_path)
  open(newunit=u_in, file=trim(in_path), access='stream', form='unformatted', status='old')
  open(newunit=u_out, file=trim(out_path), access='stream', form='unformatted', status='replace')
  read(u_in) nrch, mxncomp, nsteps, frnw_col
  allocate(frnw(nrch, frnw_col))
  read(u_in) frnw
  read(u_in) timestep_ar, para_ar
  allocate(z(mxncomp, nrch), bo(mxncomp, nrch), traps(mxncomp, nrch), tw(mxncomp, nrch))
  allocate(twcc(mxncomp, nrch), mann(mxncomp, nrch), manncc(mxncomp, nrch), dx(mxncomp, nrch))
  allocate(iniq(mxncomp, nrch))
  read(u_in) z, bo, traps, tw, twcc, mann, manncc, dx, iniq
  allocate(so(mxncomp, nrch), rdx(mxncomp, nrch), z_thalweg(mxncomp, nrch))
  so = 0.0d0
  rdx = 0.0d0
  z_thalweg = 0.0d0
  allocate(size_bathy(mxncomp, nrch), usgs_da_reach(nrch))
  size_bathy = 0
  usgs_da_reach = 0
  allocate(qlat(1, mxncomp, nrch), ubcd(1, nrch), dbcd(2), qtrib(2, nrch), usgs_da(1, nrch))
  ubcd = 0.0d0
  usgs_da = 0.0d0
  allocate(crosswalk(0, 0), x_bathy(0, mxncomp, nrch), z_bathy(0, mxncomp, nrch), mann_bathy(0, mxncomp, nrch))
  allocate(q_ev(2, mxncomp, nrch), elv_ev(2, mxncomp, nrch), depth_ev(2, mxncomp, nrch))

  do step = 1, nsteps
    read(u_in) qlat, qtrib, dbcd
    call diffnw(timestep_ar, 1, 1, 2, 2, 2, 1, mxncomp, nrch, z, bo, traps, tw, twcc, mann, manncc, so, dx, &
                iniq, frnw_col, frnw, qlat, ubcd, dbcd, qtrib, 11, para_ar, 0, x_bathy, z_bathy, mann_bathy, &
                size_bathy, usgs_da, usgs_da_reach, rdx, 0, 0, crosswalk, z_thalweg, q_ev, elv_ev, depth_ev)
    write(u_out) q_ev, elv_ev, depth_ev
    iniq = q_ev(2, :, :)
  end do
  close(u_in)
  close(u_out)
end program run_diffusive_wave
