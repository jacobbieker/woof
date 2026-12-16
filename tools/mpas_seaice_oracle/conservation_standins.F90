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

end module mpas_stream_manager
