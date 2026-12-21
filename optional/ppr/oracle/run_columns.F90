! run_columns INPUT OUTPUT: PPR's own rmap1d (ppr_1d.F90, unmodified) on a set
! of columns, called as E3SM's ocn_remap_vert_state calls it (one block, nDoFs
! 1, bcon_loose ends, wall_lims mono_limit). Little-endian stream input:
! int32 nc, nl, nv, order, limiter; int32 top(nc), bottom(nc); real64
! now(nl+1,nc), new(nl+1,nc), data(nv,nl,nc). Output: data after the remap.
program run_columns
  use ppr_1d
  use iso_fortran_env, only: int32, real64
  implicit none
  character(len=1024) :: arg
  integer(int32) :: head(5)
  integer(int32), allocatable :: top(:), bottom(:)
  real(real64), allocatable :: now(:,:), new(:,:), f(:,:,:), dnow(:,:,:), dnew(:,:,:)
  type(rmap_work) :: work
  type(rmap_opts) :: opts
  type(rcon_ends), allocatable :: lo(:), up(:)
  integer :: nc, nl, nv, c, kt, kb, n

  call get_command_argument(1, arg)
  open(10, file=trim(arg), access='stream', form='unformatted', status='old')
  read(10) head
  nc = head(1); nl = head(2); nv = head(3)
  allocate(top(nc), bottom(nc), now(nl+1,nc), new(nl+1,nc), f(nv,nl,nc))
  read(10) top, bottom, now, new, f
  close(10)
  select case (head(4))
  case (1); opts%cell_meth = pcm_method
  case (2); opts%cell_meth = plm_method
  case (3); opts%cell_meth = ppm_method; opts%edge_meth = p3e_method
  case (5); opts%cell_meth = pqm_method; opts%edge_meth = p5e_method
  case default; stop 2
  end select
  select case (head(5))
  case (0); opts%cell_lims = null_limit
  case (1); opts%cell_lims = mono_limit
  case (2); opts%cell_lims = weno_limit
  case default; stop 2
  end select
  opts%wall_lims = mono_limit
  allocate(dnow(1,nv,nl+1), dnew(1,nv,nl+1), lo(nv), up(nv))
  lo%bcopt = bcon_loose; up%bcopt = bcon_loose
  dnow = 0; dnew = 0
  call work%init(nl+1, nv, opts)
  do c = 1, nc
    kt = top(c); kb = bottom(c); n = kb - kt + 1
    if (n < 1) cycle
    dnow(1,:,1:n) = f(:,kt:kb,c)
    call rmap1d(n+1, n+1, nv, 1, now(kt:kb+1,c), new(kt:kb+1,c), dnow, dnew, lo, up, work, opts)
    f(:,kt:kb,c) = dnew(1,:,1:n)
  end do
  call get_command_argument(2, arg)
  open(11, file=trim(arg), access='stream', form='unformatted', status='replace')
  write(11) f
  close(11)
end program run_columns
