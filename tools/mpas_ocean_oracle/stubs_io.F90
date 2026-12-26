! The init mode's isomip_plus reads its topography file through MPAS's I/O
! layer (ocn_init_validate_isomip_plus: MPAS_io_open and MPAS_io_inq_dim for
! the x and y extents; ocn_init_setup_isomip_plus_read_topo: a stream of
! seven fields).  The oracle has no files: these stand-ins answer from the
! input stream's 'topography' pool, which run_init.F90 names in
! stub_topography_pool before the case runs.  A field the pool lacks, or of
! another extent, is a stop that names it.  Compiled only for run_init
! (build.sh's init/ directory).
module mpas_io
  use mpas_kind_types
  use mpas_pool_routines
  implicit none
  public

  integer, parameter :: MPAS_IO_READ = 1, MPAS_IO_WRITE = 2
  integer, parameter :: MPAS_IO_NETCDF = 3, MPAS_IO_PNETCDF = 4

  type MPAS_IO_Handle_type
    logical :: initialized = .false.
  end type MPAS_IO_Handle_type

  ! run_init.F90 points it at the input stream's 'topography' pool
  type(MPAS_pool_type), pointer :: stub_topography_pool => null()

contains

  type(MPAS_IO_Handle_type) function MPAS_io_open(filename, mode, ioformat, ioContext, clobber_file, &
       truncate_file, ierr)
    character(len=*), intent(in) :: filename
    integer, intent(in) :: mode, ioformat
    type(mpas_io_context_type), pointer :: ioContext
    logical, intent(in), optional :: clobber_file, truncate_file
    integer, intent(out), optional :: ierr
    MPAS_io_open % initialized = associated(stub_topography_pool)
    if (present(ierr)) ierr = merge(0, 1, associated(stub_topography_pool))
  end function MPAS_io_open

  ! the extent of the pool's 1-d field named dimname ('x', 'y')
  subroutine MPAS_io_inq_dim(handle, dimname, dimsize, ierr)
    type(MPAS_IO_Handle_type), intent(inout) :: handle
    character(len=*), intent(in) :: dimname
    integer, intent(out) :: dimsize
    integer, intent(out), optional :: ierr
    real(kind=RKIND), dimension(:), pointer :: a
    dimsize = 0
    if (present(ierr)) ierr = 1
    if (.not. associated(stub_topography_pool)) return
    if (.not. stub_pool_has(stub_topography_pool, dimname)) return
    call mpas_pool_get_array(stub_topography_pool, dimname, a)
    dimsize = size(a)
    if (present(ierr)) ierr = 0
  end subroutine MPAS_io_inq_dim

  subroutine MPAS_io_close(handle, ierr)
    type(MPAS_IO_Handle_type), intent(inout) :: handle
    integer, intent(out), optional :: ierr
    handle % initialized = .false.
    if (present(ierr)) ierr = 0
  end subroutine MPAS_io_close

end module mpas_io

module mpas_io_streams
  use mpas_kind_types
  use mpas_pool_routines
  use mpas_io
  implicit none
  public

  integer, parameter, private :: maxStreamFields = 16

  type stream_field_1d
    type(field1DReal), pointer :: f => null()
  end type stream_field_1d

  type stream_field_2d
    type(field2DReal), pointer :: f => null()
  end type stream_field_2d

  type MPAS_Stream_type
    integer :: n1 = 0, n2 = 0
    type(stream_field_1d), dimension(maxStreamFields) :: f1
    type(stream_field_2d), dimension(maxStreamFields) :: f2
  end type MPAS_Stream_type

  interface MPAS_streamAddField
    module procedure stream_add_1d, stream_add_2d
  end interface MPAS_streamAddField

contains

  subroutine MPAS_createStream(stream, ioContext, fileName, ioFormat, ioDirection, precision, clobberRecords, &
       truncateFile, ierr)
    type(MPAS_Stream_type), intent(out) :: stream
    type(mpas_io_context_type), pointer :: ioContext
    character(len=*), intent(in) :: fileName
    integer, intent(in) :: ioFormat, ioDirection
    integer, intent(in), optional :: precision
    logical, intent(in), optional :: clobberRecords, truncateFile
    integer, intent(out), optional :: ierr
    stream % n1 = 0
    stream % n2 = 0
    if (present(ierr)) ierr = merge(0, 1, associated(stub_topography_pool))
  end subroutine MPAS_createStream

  subroutine stream_add_1d(stream, field, ierr)
    type(MPAS_Stream_type), intent(inout) :: stream
    type(field1DReal), intent(in), target :: field
    integer, intent(out), optional :: ierr
    if (stream % n1 == maxStreamFields) stop 'stubs_io: too many 1-d stream fields'
    stream % n1 = stream % n1 + 1
    stream % f1(stream % n1) % f => field
    if (present(ierr)) ierr = 0
  end subroutine stream_add_1d

  subroutine stream_add_2d(stream, field, ierr)
    type(MPAS_Stream_type), intent(inout) :: stream
    type(field2DReal), intent(in), target :: field
    integer, intent(out), optional :: ierr
    if (stream % n2 == maxStreamFields) stop 'stubs_io: too many 2-d stream fields'
    stream % n2 = stream % n2 + 1
    stream % f2(stream % n2) % f => field
    if (present(ierr)) ierr = 0
  end subroutine stream_add_2d

  ! every field's words from the pool field of its fieldName (one frame)
  subroutine MPAS_readStream(stream, frame, ierr)
    type(MPAS_Stream_type), intent(inout) :: stream
    integer, intent(in) :: frame
    integer, intent(out), optional :: ierr
    real(kind=RKIND), dimension(:), pointer :: a1
    real(kind=RKIND), dimension(:,:), pointer :: a2
    integer :: i
    if (.not. associated(stub_topography_pool)) stop 'stubs_io: no topography pool'
    do i = 1, stream % n1
       associate (f => stream % f1(i) % f)
         call mpas_pool_get_array(stub_topography_pool, trim(f % fieldName), a1)
         if (any(shape(a1) /= shape(f % array))) then
            print *, 'stubs_io: ', trim(f % fieldName), ' has extent ', shape(a1), ', not ', shape(f % array)
            stop 14
         end if
         f % array(:) = a1(:)
       end associate
    end do
    do i = 1, stream % n2
       associate (f => stream % f2(i) % f)
         call mpas_pool_get_array(stub_topography_pool, trim(f % fieldName), a2)
         if (any(shape(a2) /= shape(f % array))) then
            print *, 'stubs_io: ', trim(f % fieldName), ' has extent ', shape(a2), ', not ', shape(f % array)
            stop 14
         end if
         f % array(:,:) = a2(:,:)
       end associate
    end do
    if (present(ierr)) ierr = 0
  end subroutine MPAS_readStream

  subroutine MPAS_closeStream(stream, ierr)
    type(MPAS_Stream_type), intent(inout) :: stream
    integer, intent(out), optional :: ierr
    stream % n1 = 0
    stream % n2 = 0
    if (present(ierr)) ierr = 0
  end subroutine MPAS_closeStream

end module mpas_io_streams
