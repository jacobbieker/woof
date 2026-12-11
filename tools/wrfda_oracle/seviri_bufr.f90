! Write a synthetic SEVIRI clear-sky BUFR file (subset NC021043) as WRFDA's
! da_read_obs_bufrseviri reads it, for the 4D.6.A2 radiance gate.
!
! usage: seviri_bufr <table.dx> <pixels.txt> <out.bufr>
! pixels.txt: two lines per pixel,
!   year month day hour minute second lat lon satzen solzen clear%
!   tb(1:12)
! (tb in K; a value >= 1e9 is written missing).  The first message holds one
! dummy pixel: da_read_obs_bufrseviri calls readmg once to learn the subset
! and then loops on ireadmg, so the first message's subsets are never read
! (da_read_obs_bufrseviri.inc:206 and :285).  Linked against WRFDA's own
! var/external/bufr/libbufr.a, so the file reads back with the same BUFRLIB.
program seviri_bufr
   implicit none
   character(len=256) :: dx, pix, out
   integer, parameter :: ldx = 11, lout = 12, lin = 13
   real(8) :: hdr(11), cld(1), tb(1, 12), v(11)
   integer :: idate, iret, ios, n
   call get_command_argument(1, dx)
   call get_command_argument(2, pix)
   call get_command_argument(3, out)
   open(ldx, file=trim(dx), status='old', form='formatted')
   open(lout, file=trim(out), status='replace', form='unformatted')
   open(lin, file=trim(pix), status='old', form='formatted')
   call datelen(10)
   call openbf(lout, 'OUT', ldx)
   n = 0
   do
      read(lin, *, iostat=ios) v
      if (ios /= 0) exit
      hdr(1) = 57.0d0                     ! SAID 57: Meteosat-10 (MSG-3), WRFDA's satellite_id 3
      hdr(2:7) = v(1:6)
      hdr(8:9) = v(7:8)
      hdr(10:11) = v(9:10)
      cld(1) = v(11)
      idate = nint(v(1)) * 1000000 + nint(v(2)) * 10000 + nint(v(3)) * 100 + nint(v(4))
      call openmb(lout, 'NC021043', idate)
      call ufbint(lout, hdr, 11, 1, iret, 'SAID YEAR MNTH DAYS HOUR MINU SECO CLATH CLONH SAZA SOZA')
      call ufbint(lout, cld, 1, 1, iret, 'NCLDMNT')
      call read_tb(lin, tb, ios)
      if (ios /= 0) stop 'pixels.txt: a pixel line without its 12 brightness temperatures'
      call ufbrep(lout, tb, 1, 12, iret, 'TMBRST')
      call writsb(lout)
      n = n + 1
      if (n == 1) call closmg(lout)          ! the dummy pixel: a message of its own
   end do
   call closbf(lout)
   print '(a,i0,a)', 'seviri_bufr: ', n, ' pixels (the first one the reader skips)'
contains
   subroutine read_tb(lu, tb, ios)
      integer, intent(in) :: lu
      real(8), intent(out) :: tb(1, 12)
      integer, intent(out) :: ios
      real(8) :: bmiss
      integer :: c
      read(lu, *, iostat=ios) tb(1, :)
      bmiss = 10.0d10
      do c = 1, 12
         if (tb(1, c) >= 1.0d9) tb(1, c) = bmiss
      end do
   end subroutine read_tb
end program seviri_bufr
