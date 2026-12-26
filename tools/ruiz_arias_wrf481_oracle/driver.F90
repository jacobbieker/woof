! Reads inputs.bin (native stream: int32 n, int32 g, real solcon(g), then
! coszen, swdown, ht as (n, g)), zeroes SWDDIR/SWDDNI/SWDDIF as WRF's
! driver does at the top of every radiation call (:1724-1726), calls the
! cut split once per solcon group, and writes outputs.bin: swddir, swddni,
! swddif as (n, g).
program run_ruiz_arias
   implicit none
   integer :: n, g, k
   real, allocatable :: solcon(:), coszen(:,:), swdown(:,:), ht(:,:)
   real, allocatable :: swddir(:,:), swddni(:,:), swddif(:,:)
   open(10, file='inputs.bin', access='stream', form='unformatted', status='old')
   read(10) n, g
   allocate(solcon(g), coszen(n,g), swdown(n,g), ht(n,g))
   allocate(swddir(n,g), swddni(n,g), swddif(n,g))
   read(10) solcon, coszen, swdown, ht
   close(10)
   swddir = 0.; swddni = 0.; swddif = 0.
   do k = 1, g
      call wrf_ruiz_arias(n, solcon(k), coszen(:,k), swdown(:,k), ht(:,k), &
                          swddir(:,k), swddni(:,k), swddif(:,k))
   end do
   open(11, file='outputs.bin', access='stream', form='unformatted', status='replace')
   write(11) swddir, swddni, swddif
   close(11)
end program run_ruiz_arias
