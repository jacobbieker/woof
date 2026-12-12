! The init mode's ziso adds a 'y_period' attribute to every output stream; the
! oracle has no streams, so the iteration yields none.  Compiled only for
! run_init (build.sh's init/ directory): the E3SM oracle has its own module.
module mpas_stream_manager
  use mpas_kind_types
  use mpas_derived_types
  implicit none
  public
  integer, parameter :: MPAS_STREAM_INPUT = 1, MPAS_STREAM_OUTPUT = 2, MPAS_STREAM_INPUT_OUTPUT = 3

  interface mpas_stream_mgr_add_att
    module procedure mpas_stream_mgr_add_att_real
  end interface

contains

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
