! Framework stand-ins the conservation-check analysis member
! (mpas_seaice_conservation_check.F, compiled verbatim) USEs on top of
! tools/mpas_ocean_oracle/stubs.F90: the stream manager's alarm test.  The
! member asks whether its output stream's alarm rings; the driver
! (run_conservation_check.F90) sets the answer for each step in
! stub_alarm_ringing.  No arithmetic.

module mpas_stream_manager
  use mpas_kind_types
  use mpas_derived_types
  implicit none
  private
  public :: MPAS_stream_mgr_ringing_alarms, stub_alarm_ringing
  public :: MPAS_STREAM_INPUT, MPAS_STREAM_OUTPUT, MPAS_STREAM_INPUT_OUTPUT, &
            mpas_stream_mgr_begin_iteration, mpas_stream_mgr_get_next_stream, mpas_stream_mgr_add_att

  integer, parameter :: MPAS_STREAM_INPUT = 1, MPAS_STREAM_OUTPUT = 2, MPAS_STREAM_INPUT_OUTPUT = 3

  interface mpas_stream_mgr_add_att
    module procedure mpas_stream_mgr_add_att_real
  end interface

  logical :: stub_alarm_ringing = .false.

contains

  logical function MPAS_stream_mgr_ringing_alarms(manager, streamID, direction, ierr)
    type(MPAS_streamManager_type), intent(inout) :: manager
    character(len=*), intent(in), optional :: streamID
    integer, intent(in), optional :: direction
    integer, intent(out), optional :: ierr
    if (present(ierr)) ierr = 0
    MPAS_stream_mgr_ringing_alarms = stub_alarm_ringing
  end function MPAS_stream_mgr_ringing_alarms

  subroutine mpas_stream_mgr_begin_iteration(manager, streamID, ierr)
    type(MPAS_streamManager_type), pointer :: manager
    character(len=*), intent(in), optional :: streamID
    integer, intent(out), optional :: ierr
    if (present(ierr)) ierr = 0
  end subroutine mpas_stream_mgr_begin_iteration

  logical function mpas_stream_mgr_get_next_stream(manager, streamID, directionProperty, activeProperty, &
       immutableProperty, ierr)
    type(MPAS_streamManager_type), pointer :: manager
    character(len=StrKIND), intent(out) :: streamID
    integer, intent(out), optional :: directionProperty
    logical, intent(out), optional :: activeProperty, immutableProperty
    integer, intent(out), optional :: ierr
    streamID = ''
    if (present(ierr)) ierr = 0
    mpas_stream_mgr_get_next_stream = .false.
  end function mpas_stream_mgr_get_next_stream

  subroutine mpas_stream_mgr_add_att_real(manager, attName, attVal, streamID, ierr)
    type(MPAS_streamManager_type), pointer :: manager
    character(len=*), intent(in) :: attName
    real(kind=RKIND), intent(in) :: attVal
    character(len=*), intent(in), optional :: streamID
    integer, intent(out), optional :: ierr
    stop 14
  end subroutine mpas_stream_mgr_add_att_real

end module mpas_stream_manager
