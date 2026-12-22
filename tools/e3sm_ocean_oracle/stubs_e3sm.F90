! Framework stand-ins the E3SM v3.2.0 MPAS-Ocean modules USE on top of
! tools/mpas_ocean_oracle/stubs.F90 (which this oracle compiles as it is).
!
! E3SM's ocean names the stream manager, the forcing groups (monthly
! climatologies read from streams) and the reproducible global sum.  The
! split-explicit steps this oracle drives reach none of them: those routines
! stop by name if called, and carry no arithmetic.  The split-implicit step
! (mpas_ocn_time_integration_si.F) reaches the reproducible multi-field sum
! of products (partition-match mode) and MPI_Allreduce (its other
! reductions): one-rank stand-ins below, each the rank's own words: the
! reproducible sum's local Knuth double-double accumulation verbatim (an
! allreduce over one rank returns its input), MPI_Allreduce a copy.  The
! LAPACK routines its 'ras' and 'block_jacobi' preconditioners call are
! Reference LAPACK's own (lapack/, compiled by build.sh).

module mpas_stream_manager
  use mpas_kind_types
  use mpas_derived_types
  implicit none
  private
  public :: mpas_stream_mgr_stream_exists, mpas_stream_mgr_block_write

contains

  logical function mpas_stream_mgr_stream_exists(manager, streamID)
    type(MPAS_streamManager_type), intent(in) :: manager
    character(len=*), intent(in) :: streamID
    mpas_stream_mgr_stream_exists = .false.
  end function mpas_stream_mgr_stream_exists

  subroutine mpas_stream_mgr_block_write(manager, writeBlock, streamID, forceWriteNow)
    type(MPAS_streamManager_type), intent(inout) :: manager
    type(block_type), intent(in) :: writeBlock
    character(len=*), intent(in) :: streamID
    logical, intent(in) :: forceWriteNow
    print *, 'oracle stub: mpas_stream_mgr_block_write (no streams here)'
    stop 8
  end subroutine mpas_stream_mgr_block_write

end module mpas_stream_manager

module mpas_forcing
  ! the monthly-climatology readers (ohlmann00's chlorophyll, surface
  ! salinity restoring, ecosys): not driven here
  use mpas_kind_types
  use mpas_derived_types
  implicit none
  private
  public :: MPAS_forcing_group_type, MPAS_forcing_init_group, MPAS_forcing_init_field, &
            MPAS_forcing_init_field_data, MPAS_forcing_get_forcing, MPAS_forcing_write_restart_times

  type MPAS_forcing_group_type
    integer :: unused = 0
  end type MPAS_forcing_group_type

contains

  subroutine refuse(name)
    character(len=*), intent(in) :: name
    print *, 'oracle stub: ', name, ' (no forcing streams here)'
    stop 8
  end subroutine refuse

  subroutine MPAS_forcing_init_group(forcingGroupHead, forcingGroupName, domain, startTime, &
                                     forcingCycleStart, forcingCycleDuration, restart)
    type(MPAS_forcing_group_type), pointer :: forcingGroupHead
    character(len=*), intent(in) :: forcingGroupName, startTime, forcingCycleStart, forcingCycleDuration
    type(domain_type) :: domain
    logical, intent(in) :: restart
    if (trim(forcingGroupName) == 'shortwave_monthly_observations') return  ! the stream holds its fields
    call refuse('MPAS_forcing_init_group')
  end subroutine MPAS_forcing_init_group

  subroutine MPAS_forcing_init_field(streamManager, forcingGroupHead, forcingGroupName, forcingName, &
                                     forcingStreamID, poolname, fieldname, interpolationType, &
                                     forcingReferenceTimeStr, forcingIntervalStr)
    type(MPAS_streamManager_type), intent(inout) :: streamManager
    type(MPAS_forcing_group_type), pointer :: forcingGroupHead
    character(len=*), intent(in) :: forcingGroupName, forcingName, forcingStreamID, poolname, fieldname, &
                                    interpolationType, forcingReferenceTimeStr, forcingIntervalStr
    if (trim(forcingGroupName) == 'shortwave_monthly_observations') return
    call refuse('MPAS_forcing_init_field')
  end subroutine MPAS_forcing_init_field

  subroutine MPAS_forcing_init_field_data(forcingGroupHead, forcingGroupName, streamManager, restart, &
                                          forcingInitialStatus)
    type(MPAS_forcing_group_type), pointer :: forcingGroupHead
    character(len=*), intent(in) :: forcingGroupName
    type(MPAS_streamManager_type), intent(inout) :: streamManager
    logical, intent(in) :: restart, forcingInitialStatus
    if (trim(forcingGroupName) == 'shortwave_monthly_observations') return
    call refuse('MPAS_forcing_init_field_data')
  end subroutine MPAS_forcing_init_field_data

  subroutine MPAS_forcing_get_forcing(forcingGroupHead, forcingGroupName, streamManager, dt)
    type(MPAS_forcing_group_type), pointer :: forcingGroupHead
    character(len=*), intent(in) :: forcingGroupName
    type(MPAS_streamManager_type), intent(inout) :: streamManager
    real(kind=RKIND), intent(in) :: dt
    call refuse('MPAS_forcing_get_forcing')
  end subroutine MPAS_forcing_get_forcing

  subroutine MPAS_forcing_write_restart_times(forcingGroupHead)
    type(MPAS_forcing_group_type), pointer :: forcingGroupHead
    call refuse('MPAS_forcing_write_restart_times')
  end subroutine MPAS_forcing_write_restart_times

end module mpas_forcing

module mpas_global_sum_mod
  ! the reproducible global sum: the one-field forms (surface salinity
  ! restoring's mean) are not driven here; the multi-field sum of products
  ! is the split-implicit solver's partition-match reduction
  use mpas_kind_types
  implicit none
  private
  public :: mpas_global_sum, mpas_global_sum_nfld

  interface mpas_global_sum
    module procedure global_sum_1, global_sum_2
  end interface mpas_global_sum

  interface mpas_global_sum_nfld
    module procedure global_sum_prod_nfld_r8d1
  end interface mpas_global_sum_nfld

contains

  ! globalSumProdNfldR8d1 (mpas_global_sum_mod.F) on one rank: each field's
  ! local sum of products by Knuth's double-double accumulation, word for
  ! word (cells inner, fields outer), and its high word; MPI_ALLREDUCE with
  ! the MPI_SUMDD operator over one rank returns the local sum unchanged
  function global_sum_prod_nfld_r8d1(array, array2, mpiComm, indxRange) result(globalSum)
    real(kind=RKIND), dimension(:,:), intent(in) :: array, array2
    integer, intent(in) :: mpiComm
    integer, intent(in), dimension(:), optional :: indxRange
    real(kind=RKIND), dimension(size(array,dim=2)) :: globalSum
    integer :: ifld, nFields, i, imin, imax
    real(kind=RKIND) :: t1, t2, e, prod
    complex(kind=RKIND), dimension(size(array,dim=2)) :: localSum

    nFields = size(array,dim=2)
    if (present(indxRange)) then
      imin = indxRange(1)
      imax = indxRange(2)
    else
      imin = 1
      imax = size(array,dim=1)
    endif
    do ifld=1,nFields
      localSum(ifld) = cmplx(0.d0,0.d0)
      do i=imin,imax
        prod = array(i,ifld)*array2(i,ifld)
        t1 = prod + real(localSum(ifld))
        e  = t1 - prod
        t2 = ((real(localSum(ifld)) - e) + (prod - (t1 - e))) &
                + aimag(localSum(ifld))
        localSum(ifld) = cmplx (t1 + t2, t2 - ((t1 + t2) - t1), RKIND)
      end do
    end do
    globalSum(:) = real(localSum(:))
  end function global_sum_prod_nfld_r8d1

  real(kind=RKIND) function global_sum_1(a, comm, indices)
    real(kind=RKIND), dimension(:), intent(in) :: a
    integer, intent(in) :: comm
    integer, dimension(:), intent(in) :: indices
    print *, 'oracle stub: mpas_global_sum (not driven here)'
    stop 8
  end function global_sum_1

  real(kind=RKIND) function global_sum_2(a, b, comm, indices)
    real(kind=RKIND), dimension(:), intent(in) :: a, b
    integer, intent(in) :: comm
    integer, dimension(:), intent(in) :: indices
    print *, 'oracle stub: mpas_global_sum (not driven here)'
    stop 8
  end function global_sum_2

end module mpas_global_sum_mod

! Framework routines E3SM's sources call with no interface in scope (real
! MPAS reaches them through mpas_pool_routines' and mpas_dmpar's public USE
! chains): external procedures here.  One block, one thread: the barrier is
! nothing, and a halo exchange or an
! MPI shutdown (GM's and Redi's error exits, the wetting-and-drying halo) stops.
subroutine mpas_threading_barrier()
end subroutine mpas_threading_barrier

subroutine mpas_dmpar_finalize(dminfo)
  use mpas_derived_types
  implicit none
  type(dm_info), intent(inout) :: dminfo
  print *, 'oracle stub: mpas_dmpar_finalize (an error exit)'
  stop 8
end subroutine mpas_dmpar_finalize

subroutine mpas_dmpar_field_halo_exch(domain, fieldName)
  use mpas_derived_types
  implicit none
  type(domain_type), intent(inout) :: domain
  character(len=*), intent(in) :: fieldName
  print *, 'oracle stub: mpas_dmpar_field_halo_exch of ', trim(fieldName), ' outside mpas_dmpar'
  stop 8
end subroutine mpas_dmpar_field_halo_exch

! RK4's copy of the state pool into the provisional one its init cloned
! (mpas_pool_routines' public name): every real array of time level 1 (the
! stub keeps a field's level 2 as NAME@2), subpools recursively
recursive subroutine mpas_pool_copy_pool(srcPool, destPool, overrideTimeLevels)
  use mpas_derived_types
  implicit none
  type(mpas_pool_type), intent(in) :: srcPool
  type(mpas_pool_type), intent(inout) :: destPool
  integer, intent(in) :: overrideTimeLevels
  integer :: i, j
  do i = 1, srcPool % n
    if (index(srcPool % e(i) % name, '@') /= 0) cycle
    do j = 1, destPool % n
      if (destPool % e(j) % name == srcPool % e(i) % name) exit
    end do
    if (j > destPool % n) then
      print *, 'oracle stub: mpas_pool_copy_pool: no member ', trim(srcPool % e(i) % name)
      stop 8
    end if
    if (associated(srcPool % e(i) % r1)) destPool % e(j) % r1(:) = srcPool % e(i) % r1(:)
    if (associated(srcPool % e(i) % r2)) destPool % e(j) % r2(:,:) = srcPool % e(i) % r2(:,:)
    if (associated(srcPool % e(i) % r3)) destPool % e(j) % r3(:,:,:) = srcPool % e(i) % r3(:,:,:)
    if (associated(srcPool % e(i) % sub)) &
      call mpas_pool_copy_pool(srcPool % e(i) % sub, destPool % e(j) % sub, overrideTimeLevels)
  end do
end subroutine mpas_pool_copy_pool

! MPI_Allreduce over one rank (the split-implicit reductions' MPI_SUM of
! MPI_REAL8 words, mpif.h here): the rank's own words
subroutine MPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm, ierr)
  implicit none
  include 'mpif.h'
  integer, intent(in) :: count, datatype, op, comm
  real(kind=8), dimension(count), intent(in) :: sendbuf
  real(kind=8), dimension(count), intent(out) :: recvbuf
  integer, intent(out) :: ierr
  if (datatype /= MPI_REAL8 .or. op /= MPI_SUM) then
    print *, 'oracle stub: MPI_Allreduce of other than an MPI_SUM of MPI_REAL8'
    stop 8
  end if
  recvbuf(:) = sendbuf(:)
  ierr = 0
end subroutine MPI_Allreduce
