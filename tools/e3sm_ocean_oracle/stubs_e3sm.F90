! Framework stand-ins the E3SM v3.2.0 MPAS-Ocean modules USE on top of
! tools/mpas_ocean_oracle/stubs.F90 (which this oracle compiles as it is).
!
! E3SM's ocean names the stream manager, the forcing groups (monthly
! climatologies read from streams) and the reproducible global sum.  The
! split-explicit step this oracle drives reaches none of them: every routine
! here stops by name if called, and carries no arithmetic.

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
    call refuse('MPAS_forcing_init_group')
  end subroutine MPAS_forcing_init_group

  subroutine MPAS_forcing_init_field(streamManager, forcingGroupHead, forcingGroupName, forcingName, &
                                     forcingStreamID, poolname, fieldname, interpolationType, &
                                     forcingReferenceTimeStr, forcingIntervalStr)
    type(MPAS_streamManager_type), intent(inout) :: streamManager
    type(MPAS_forcing_group_type), pointer :: forcingGroupHead
    character(len=*), intent(in) :: forcingGroupName, forcingName, forcingStreamID, poolname, fieldname, &
                                    interpolationType, forcingReferenceTimeStr, forcingIntervalStr
    call refuse('MPAS_forcing_init_field')
  end subroutine MPAS_forcing_init_field

  subroutine MPAS_forcing_init_field_data(forcingGroupHead, forcingGroupName, streamManager, restart, &
                                          forcingInitialStatus)
    type(MPAS_forcing_group_type), pointer :: forcingGroupHead
    character(len=*), intent(in) :: forcingGroupName
    type(MPAS_streamManager_type), intent(inout) :: streamManager
    logical, intent(in) :: restart, forcingInitialStatus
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
  ! the reproducible global sum (surface salinity restoring's mean): not driven here
  use mpas_kind_types
  implicit none
  private
  public :: mpas_global_sum

  interface mpas_global_sum
    module procedure global_sum_1, global_sum_2
  end interface mpas_global_sum

contains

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
