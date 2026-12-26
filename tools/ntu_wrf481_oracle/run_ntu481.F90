! Drive WRF v4.8.1 module_mp_ntu (mp_physics = 56) over a column batch.
!
! The batch is tools/ntu_wrf461_oracle/make_columns.py's format.  Every value
! written was returned by NTU_INIT or MP_NTU; this program only builds the
! WRF-shaped arrays (ims:ime, kms:kme, jms:jme) and dumps the results.  It
! never reimplements scheme arithmetic.  v4.8.1's MP_NTU also returns the
! effective radii (has_reqc/has_reqi/has_reqs) and REFL_10CM (DBZM under
! diagflag .AND. do_radar_ref == 1); WRF's driver passes both OPTIONAL
! arguments, and so does this program.
!
! usage: run_ntu481 BATCH.bin OUT.bin HAS_REQ(0|1) DIAG(0|1)
program run_ntu481
  use module_mp_ntu
  implicit none
  integer, parameter :: nmass = 33
  integer :: hdr(8), ncol, nz, nsteps, ccnty, irst, istep, f, uin, uout, kme
  integer :: has_req, idiag
  logical :: restart, diagflag
  real :: dt
  real, allocatable :: m(:,:,:,:)        ! (ncol, kme, 1, nmass)
  real, allocatable :: w(:,:,:), phb(:,:,:), ph(:,:,:), pb(:,:,:)
  real, allocatable :: rec(:,:,:), rei(:,:,:), res(:,:,:), dbzm(:,:,:)
  real, allocatable :: rainnc(:,:), rainncv(:,:), snownc(:,:), snowncv(:,:)
  real, allocatable :: grapnc(:,:), grapncv(:,:), hailnc(:,:), hailncv(:,:)
  real, allocatable :: sr(:,:), xland(:,:), buf2(:,:), buf1(:)
  character(len=1024) :: pin, pout, arg

  call get_command_argument(1, pin)
  call get_command_argument(2, pout)
  call get_command_argument(3, arg); read(arg, *) has_req
  call get_command_argument(4, arg); read(arg, *) idiag
  diagflag = idiag /= 0
  if (kind(1.0) /= 4) error stop 3
  open(newunit=uin, file=trim(pin), access='stream', form='unformatted', &
       status='old', action='read')
  read(uin) hdr
  if (hdr(1) /= int(z'4E545531')) error stop 4
  ncol = hdr(2); nz = hdr(3); nsteps = hdr(4); ccnty = hdr(5); irst = hdr(6)
  restart = irst /= 0
  read(uin) dt
  kme = nz + 1
  allocate(m(ncol, kme, 1, nmass), w(ncol, kme, 1), phb(ncol, kme, 1), &
           ph(ncol, kme, 1), pb(ncol, kme, 1), rec(ncol, kme, 1), &
           rei(ncol, kme, 1), res(ncol, kme, 1), dbzm(ncol, kme, 1))
  allocate(rainnc(ncol,1), rainncv(ncol,1), snownc(ncol,1), snowncv(ncol,1), &
           grapnc(ncol,1), grapncv(ncol,1), hailnc(ncol,1), hailncv(ncol,1), &
           sr(ncol,1), xland(ncol,1), buf2(ncol, kme), buf1(ncol))
  m = 0.; pb = 0.; rainncv = 0.; snowncv = 0.; grapncv = 0.; hailncv = 0.
  sr = 0.; rec = 0.; rei = 0.; res = 0.; dbzm = 0.
  do f = 1, nmass
    read(uin) buf2(:, 1:nz)
    m(:, 1:nz, 1, f) = buf2(:, 1:nz)
  end do
  read(uin) buf2(:, 1:kme); w(:, :, 1) = buf2
  read(uin) buf2(:, 1:kme); phb(:, :, 1) = buf2
  read(uin) buf2(:, 1:kme); ph(:, :, 1) = buf2
  read(uin) buf1; rainnc(:, 1) = buf1
  read(uin) buf1; snownc(:, 1) = buf1
  read(uin) buf1; grapnc(:, 1) = buf1
  read(uin) buf1; hailnc(:, 1) = buf1
  read(uin) buf1; xland(:, 1) = buf1
  close(uin)

  open(newunit=uout, file=trim(pout), access='stream', form='unformatted', &
       status='replace', action='write')
  call ntu_init(phb, ph, m(:,:,:,2), pb, m(:,:,:,5), m(:,:,:,6), &
                m(:,:,:,19), m(:,:,:,20), m(:,:,:,21), m(:,:,:,22), &
                m(:,:,:,23), xland, ccnty, restart, &
                1, ncol + 1, 1, 2, 1, kme, 1, ncol, 1, 1, 1, kme, &
                1, ncol, 1, 1, 1, kme)
  do f = 19, 23
    write(uout) m(:, 1:nz, 1, f)
  end do
  do istep = 1, nsteps
    call mp_ntu(istep, m(:,:,:,1), m(:,:,:,2), m(:,:,:,3), w, m(:,:,:,4), &
                dt, sr, m(:,:,:,6), m(:,:,:,7), m(:,:,:,8), m(:,:,:,9), &
                m(:,:,:,10), m(:,:,:,11), m(:,:,:,12), m(:,:,:,13), &
                m(:,:,:,14), m(:,:,:,15), m(:,:,:,16), m(:,:,:,17), &
                m(:,:,:,18), m(:,:,:,19), m(:,:,:,20), m(:,:,:,21), &
                m(:,:,:,22), m(:,:,:,23), m(:,:,:,24), m(:,:,:,25), &
                m(:,:,:,26), m(:,:,:,27), m(:,:,:,28), m(:,:,:,29), &
                m(:,:,:,30), m(:,:,:,31), m(:,:,:,32), m(:,:,:,33), &
                has_req, has_req, has_req, rec, rei, res, dbzm, &
                diagflag, 1, &
                rainnc, rainncv, snownc, snowncv, grapnc, grapncv, &
                hailnc, hailncv, &
                1, ncol + 1, 1, 2, 1, kme, 1, ncol, 1, 1, 1, kme, &
                1, ncol, 1, 1, 1, nz)
    write(uout) m(:, 1:nz, 1, 1)
    do f = 6, 33
      write(uout) m(:, 1:nz, 1, f)
    end do
    write(uout) rainnc(:,1), rainncv(:,1), snownc(:,1), snowncv(:,1), &
                grapnc(:,1), grapncv(:,1), hailnc(:,1), hailncv(:,1), sr(:,1)
    write(uout) rec(:, 1:nz, 1), rei(:, 1:nz, 1), res(:, 1:nz, 1), &
                dbzm(:, 1:nz, 1)
  end do
  close(uout)
end program run_ntu481
