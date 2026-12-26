! Drives the fork's own case 7 / case 9 smoke, dust and unspc_fine lines (ufs-community/MPAS-Model 85a3243e,
! included unchanged by extract.py) over the columns rw-mpas hands it, with the fork's vertical_interp and
! mpas_quicksort. Input and output are little-endian stream files (see tests/gefs_aerosol_oracle.rs).
program gefs_aerosol_oracle
   use mpas_kind_types
   use init_atm_vinterp
   use mpas_sort
   implicit none
   integer :: nCells, nfglevels_actual, nVertLevels, iCell, k, ilbc, ismoke, idust, ianthro
   integer, target :: slot_smoke = 1, slot_dust_fine = 2, slot_dust_coarse = 3, slot_unspc = 4
   integer, pointer :: index_smoke_fine => null(), index_dust_fine => null(), index_dust_coarse => null()
   integer, pointer :: index_unspc_fine => null()
   real (kind=RKIND), parameter :: conv_aer_kg2ug = 1.e9
   real (kind=RKIND) :: target_z
   real (kind=RKIND), allocatable :: vert_level(:), z_fg(:,:), zgrid(:,:), scalars(:,:,:)
   real (kind=RKIND), dimension(:,:), pointer :: smoke_fine_fg, dust_fine_fg, dust_coarse_fg, unspc_fine_fg
   real (kind=RKIND), dimension(:,:), pointer :: sulphate_fg, om_ho_fg, om_hi_fg, bc_ho_fg, bc_hi_fg
   real (kind=RKIND), dimension(:,:), pointer :: dust1_fg, dust2_fg, dust3_fg, dust4_fg, dust5_fg
   real (kind=RKIND), dimension(:,:), pointer :: sorted_arrQ11, sorted_arrQ12, sorted_arrQ13, sorted_arrQ14
   character(len=1024) :: input, output

   call get_command_argument(1, input)
   call get_command_argument(2, output)
   open(10, file=trim(input), access='stream', form='unformatted', status='old', convert='little_endian')
   read(10) nCells, nfglevels_actual, nVertLevels, ilbc, ismoke, idust, ianthro
   allocate(vert_level(nfglevels_actual), z_fg(nfglevels_actual,nCells), zgrid(nVertLevels+1,nCells))
   allocate(scalars(4,nVertLevels,nCells))
   read(10) vert_level, z_fg, zgrid
   ! The fork's pools: a package's first-guess arrays exist (zero where the file had no field) when it is on.
   nullify(smoke_fine_fg, dust_fine_fg, dust_coarse_fg, unspc_fine_fg)
   nullify(sulphate_fg, om_ho_fg, om_hi_fg, bc_ho_fg, bc_hi_fg)
   nullify(dust1_fg, dust2_fg, dust3_fg, dust4_fg, dust5_fg)
   if (ismoke /= 0) then
      index_smoke_fine => slot_smoke
      call field(smoke_fine_fg); call field(sulphate_fg); call field(om_ho_fg); call field(om_hi_fg)
      call field(bc_ho_fg); call field(bc_hi_fg)
   end if
   if (idust /= 0) then
      index_dust_fine => slot_dust_fine
      index_dust_coarse => slot_dust_coarse
      call field(dust_fine_fg); call field(dust_coarse_fg)
      call field(dust1_fg); call field(dust2_fg); call field(dust3_fg); call field(dust4_fg); call field(dust5_fg)
   end if
   if (ianthro /= 0) then
      index_unspc_fine => slot_unspc
      call field(unspc_fine_fg)
   end if
   close(10)

   if (associated(index_smoke_fine   )) allocate(sorted_arrQ11(2,nfglevels_actual))
   if (associated(index_dust_fine    )) allocate(sorted_arrQ12(2,nfglevels_actual))
   if (associated(index_dust_coarse  )) allocate(sorted_arrQ13(2,nfglevels_actual))
   if (associated(index_unspc_fine   )) allocate(sorted_arrQ14(2,nfglevels_actual))
   scalars(:,:,:) = 0._RKIND
   do iCell=1,nCells
      if (associated(index_smoke_fine  ) ) sorted_arrQ11(:,:) = -999.0
      if (associated(index_dust_fine   ) ) sorted_arrQ12(:,:) = -999.0
      if (associated(index_dust_coarse ) ) sorted_arrQ13(:,:) = -999.0
      if (associated(index_unspc_fine  ) ) sorted_arrQ14(:,:) = -999.0
      do k = 1, nfglevels_actual
         if (associated(index_smoke_fine  ) ) sorted_arrQ11(1,k) = z_fg(k,iCell)
         if (associated(index_dust_fine   ) ) sorted_arrQ12(1,k) = z_fg(k,iCell)
         if (associated(index_dust_coarse ) ) sorted_arrQ13(1,k) = z_fg(k,iCell)
         if (associated(index_unspc_fine  ) ) sorted_arrQ14(1,k) = z_fg(k,iCell)
         if (vert_level(k) == 200100.0) then
            if (associated(index_smoke_fine  ) ) sorted_arrQ11(1,k) = 99999.0
            if (associated(index_dust_fine   ) ) sorted_arrQ12(1,k) = 99999.0
            if (associated(index_dust_coarse ) ) sorted_arrQ13(1,k) = 99999.0
            if (associated(index_unspc_fine  ) ) sorted_arrQ14(1,k) = 99999.0
         endif
         if (ilbc == 0) then
#include "case7_combine.inc"
         else
#include "case9_combine.inc"
         end if
      end do
      if (associated(index_smoke_fine   ) )  call mpas_quicksort(nfglevels_actual, sorted_arrQ11)
      if (associated(index_dust_fine    ) )  call mpas_quicksort(nfglevels_actual, sorted_arrQ12)
      if (associated(index_dust_coarse  ) )  call mpas_quicksort(nfglevels_actual, sorted_arrQ13)
      if (associated(index_unspc_fine   ) )  call mpas_quicksort(nfglevels_actual, sorted_arrQ14)
      do k = nVertLevels, 1, -1
         target_z = 0.5 * (zgrid(k,iCell) + zgrid(k+1,iCell))
         if (ilbc == 0) then
#include "case7_interp.inc"
         else
#include "case9_interp.inc"
            if (target_z < z_fg(1,iCell) .and. k < nVertLevels) then
#include "case9_below.inc"
            endif
         end if
      end do
   end do
   open(11, file=trim(output), access='stream', form='unformatted', status='replace', convert='little_endian')
   write(11) scalars
   close(11)
contains
   subroutine field(array)
      real (kind=RKIND), dimension(:,:), pointer :: array
      allocate(array(nfglevels_actual,nCells))
      read(10) array
   end subroutine field
end program gefs_aerosol_oracle
