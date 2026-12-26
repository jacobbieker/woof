! Drive E3SM v3.2.0's coupler budget diagnostics (driver-mct/main/
! seq_diag_mct.F90: seq_diag_zero_mct, seq_diag_accum_mct,
! seq_diag_sum0_mct, seq_diag_atm_mct, seq_diag_ocn_mct, seq_diag_ice_mct and
! seq_diag_print_mct, cut verbatim with the module's head) on MCT as it is,
! over attribute vectors read from a stream and a script of calls. One task.
!
!   run_seq_diag INPUT OUTPUT
!
! INPUT (little-endian int32 unless named): lsize_a, lsize_o, lsize_i;
! samegrid_al (1: infodata's lnd_gnam is its atm_gnam); the number of calls;
! then 13 vectors, each as the length of its colon-separated field list, the
! list, and its rAttr(nflds, lsize) (r8): dom_a's data, fractions_a, a2x,
! x2a (the atmosphere's grid), dom_o's data, fractions_o, o2x, x2o, xao (the
! ocean's), dom_i's data, fractions_i, i2x, x2i (the sea ice's). A domain's
! list is its other fields; its coordinates are E3SM's, lat:lon:hgt, and its
! rAttr carries both. Then the calls, each an opcode and its arguments:
!   1 v rAttr   vector v (1-13) takes new words
!   2 o x a     seq_diag_ocn_mct with do_o2x, do_x2o, do_xao present where 1
!   3 a x       seq_diag_atm_mct with do_a2x, do_x2a present where 1
!   4 i x       seq_diag_ice_mct with do_i2x, do_x2i present where 1
!   5           seq_diag_accum_mct
!   6           seq_diag_sum0_mct
!   7 yr mon day tod stop inst daily month ann ltann ltend
!               seq_diag_print_mct at that date (do_bgc_budg false)
!   8 yr mon day tod   seq_diag_zero_mct(EClock) at that date
!   9 n mode    seq_diag_zero_mct(mode=mode)
! OUTPUT: after each call, budg_dataL, budg_dataG and budg_ns (r8,
! (f_size, c_size, p_size) each, Fortran order). The coupler's log
! (seq_diag_print_mct's tables) goes to OUTPUT.log, each print headed by the
! harness's line '#call <i>' (1-based).
program run_seq_diag
  use shr_kind_mod, only: r8 => SHR_KIND_R8
  use mct_mod
  use esmf, only: ESMF_Clock
  use seq_comm_mct, only: logunit
  use seq_infodata_mod, only: seq_infodata_type
  use component_type_mod, only: component_type
  use seq_diag_mct
  implicit none
  include 'mpif.h'
  integer, parameter :: nv = 13
  type(mct_aVect), target :: av(nv)
  type(mct_gGrid), target :: dom(3)
  type(seq_infodata_type) :: infodata
  type(component_type) :: atm, ocn, ice
  type(ESMF_Clock) :: clock
  character(len=4096) :: path_in, path_out
  character(len=:), allocatable :: rlist, mode
  integer :: lsizes(3), same, ncalls, rlen, i, v, op, uin, uout, ierr, f(3), d(11), grid
  integer, parameter :: vgrid(nv) = [1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3]

  call MPI_Init(ierr)
  call get_command_argument(1, path_in)
  call get_command_argument(2, path_out)
  open(newunit=uin, file=trim(path_in), access='stream', form='unformatted', status='old')
  open(newunit=logunit, file=trim(path_out)//'.log', form='formatted', status='replace')
  read(uin) lsizes, same, ncalls
  if (same /= 0) infodata % lnd_gnam = infodata % atm_gnam
  do i = 1, nv
     read(uin) rlen
     allocate(character(len=rlen) :: rlist)
     if (rlen > 0) read(uin) rlist
     grid = vgrid(i)
     if (i == 1 .or. i == 5 .or. i == 10) then
        call mct_gGrid_init(dom(grid), CoordChars='lat:lon:hgt', OtherChars=rlist, lsize=lsizes(grid))
        read(uin) dom(grid) % data % rAttr
     else
        call mct_aVect_init(av(i), rList=rlist, lsize=lsizes(grid))
        if (mct_aVect_nRattr(av(i)) > 0) read(uin) av(i) % rAttr
     end if
     deallocate(rlist)
  end do
  atm % dom_cx => dom(1); atm % c2x_cx => av(3); atm % x2c_cx => av(4)
  ocn % dom_cx => dom(2); ocn % c2x_cx => av(7); ocn % x2c_cx => av(8)
  ice % dom_cx => dom(3); ice % c2x_cx => av(12); ice % x2c_cx => av(13)
  open(newunit=uout, file=trim(path_out), access='stream', form='unformatted', status='replace')

  do i = 1, ncalls
     read(uin) op
     select case (op)
     case (1)
        read(uin) v
        if (v == 1 .or. v == 5 .or. v == 10) then
           read(uin) dom(vgrid(v)) % data % rAttr
        else
           read(uin) av(v) % rAttr
        end if
     case (2)
        read(uin) f
        if (f(1) /= 0 .and. f(2) /= 0 .and. f(3) /= 0) then
           call seq_diag_ocn_mct(ocn, av(9), av(6), infodata, do_o2x=.true., do_x2o=.true., do_xao=.true.)
        else if (f(1) /= 0 .and. f(2) /= 0) then
           call seq_diag_ocn_mct(ocn, av(9), av(6), infodata, do_o2x=.true., do_x2o=.true.)
        else if (f(1) /= 0 .and. f(3) /= 0) then
           call seq_diag_ocn_mct(ocn, av(9), av(6), infodata, do_o2x=.true., do_xao=.true.)
        else if (f(2) /= 0 .and. f(3) /= 0) then
           call seq_diag_ocn_mct(ocn, av(9), av(6), infodata, do_x2o=.true., do_xao=.true.)
        else if (f(1) /= 0) then
           call seq_diag_ocn_mct(ocn, av(9), av(6), infodata, do_o2x=.true.)
        else if (f(2) /= 0) then
           call seq_diag_ocn_mct(ocn, av(9), av(6), infodata, do_x2o=.true.)
        else if (f(3) /= 0) then
           call seq_diag_ocn_mct(ocn, av(9), av(6), infodata, do_xao=.true.)
        else
           call seq_diag_ocn_mct(ocn, av(9), av(6), infodata)
        end if
     case (3)
        read(uin) f(1:2)
        if (f(1) /= 0 .and. f(2) /= 0) then
           call seq_diag_atm_mct(atm, av(2), infodata, do_a2x=.true., do_x2a=.true.)
        else if (f(1) /= 0) then
           call seq_diag_atm_mct(atm, av(2), infodata, do_a2x=.true.)
        else if (f(2) /= 0) then
           call seq_diag_atm_mct(atm, av(2), infodata, do_x2a=.true.)
        else
           call seq_diag_atm_mct(atm, av(2), infodata)
        end if
     case (4)
        read(uin) f(1:2)
        if (f(1) /= 0 .and. f(2) /= 0) then
           call seq_diag_ice_mct(ice, av(11), infodata, do_i2x=.true., do_x2i=.true.)
        else if (f(1) /= 0) then
           call seq_diag_ice_mct(ice, av(11), infodata, do_i2x=.true.)
        else if (f(2) /= 0) then
           call seq_diag_ice_mct(ice, av(11), infodata, do_x2i=.true.)
        else
           call seq_diag_ice_mct(ice, av(11), infodata)
        end if
     case (5)
        call seq_diag_accum_mct()
     case (6)
        call seq_diag_sum0_mct()
     case (7)
        read(uin) d
        clock % yr = d(1); clock % mon = d(2); clock % day = d(3); clock % tod = d(4)
        write(logunit, '(a,i0)') '#call ', i
        call seq_diag_print_mct(clock, d(5) /= 0, .false., d(6), d(7), d(8), d(9), d(10), d(11), infodata)
     case (8)
        read(uin) d(1:4)
        clock % yr = d(1); clock % mon = d(2); clock % day = d(3); clock % tod = d(4)
        call seq_diag_zero_mct(EClock=clock)
     case (9)
        read(uin) rlen
        allocate(character(len=rlen) :: mode)
        read(uin) mode
        call seq_diag_zero_mct(mode=mode)
        deallocate(mode)
     case default
        error stop 9
     end select
     write(uout) budg_dataL, budg_dataG, budg_ns
  end do
  close(uin)
  close(uout)
  close(logunit)
  call MPI_Finalize(ierr)
end program run_seq_diag
