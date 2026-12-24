! WOOF-OPTIN: noahmp-v5
! The MPAS framework the Noah-MP glue oracle needs (glue_oracle.F90): pools served from a dump, configs and
! dimensions from a text file, and the module variables the glue reads.  It holds no MPAS or Noah-MP code of its own;
! UCAR's Noah-MP terms apply to it only as part of optional/noahmp_v5.
!
! Pools: records "pool/field" of oracle/dump.py's format (kind 0 integer, 1 real(4), 4 character), Fortran order,
! lower bounds 1, as MPAS allocates them.  Configs and dimensions: lines "name kind value" (kind i, r, l or c).
module mpas_pool_routines
  use mpas_kind_types
  implicit none
  type mpas_pool_type
    character(len=64) :: name = ''
  end type
  type mpas_clock_type
    integer :: unused = 0
  end type
  type nmp_record
    character(len=160) :: name = ''
    integer :: kind = -1, rank = 0
    integer :: ext(3) = 1
    real(kind=RKIND), pointer :: r1(:) => null(), r2(:,:) => null(), r3(:,:,:) => null()
    integer, pointer :: i1(:) => null()
    character(len=StrKIND), pointer :: c0 => null()
  end type
  type(nmp_record), target, save :: nmp_records(2000)
  integer, save :: nmp_nrecords = 0
  type nmp_setting
    character(len=64) :: name = ''
    character(len=1) :: kind = ' '
    integer, pointer :: i => null()
    real(kind=RKIND), pointer :: r => null()
    logical, pointer :: l => null()
    character(len=StrKIND), pointer :: c => null()
  end type
  type(nmp_setting), target, save :: nmp_settings(200)
  integer, save :: nmp_nsettings = 0
  interface mpas_pool_get_array
    module procedure get_r1, get_r2, get_r3, get_i1, get_c0
  end interface
  interface mpas_pool_get_config
    module procedure config_i, config_r, config_l, config_c
  end interface
contains
  integer function nmp_find(pool, name)
    type(mpas_pool_type), intent(in) :: pool
    character(len=*), intent(in) :: name
    integer :: k
    do k = 1, nmp_nrecords
      if (trim(nmp_records(k)%name) == trim(pool%name)//'/'//trim(name)) then
        nmp_find = k
        return
      end if
    end do
    ! a field the glue gets and never touches (output_noahmp's acc_etranixy) is not in the dump: a null pointer,
    ! so a use of it would fault rather than read invented words
    nmp_find = 0
  end function

  subroutine get_r1(pool, name, ptr, timelevel)
    type(mpas_pool_type), intent(in) :: pool
    character(len=*), intent(in) :: name
    real(kind=RKIND), pointer :: ptr(:)
    integer, intent(in), optional :: timelevel
    integer :: k
    k = nmp_find(pool, name)
    nullify(ptr)
    if (k > 0) ptr => nmp_records(k)%r1
  end subroutine
  subroutine get_r2(pool, name, ptr, timelevel)
    type(mpas_pool_type), intent(in) :: pool
    character(len=*), intent(in) :: name
    real(kind=RKIND), pointer :: ptr(:,:)
    integer, intent(in), optional :: timelevel
    integer :: k
    k = nmp_find(pool, name)
    nullify(ptr)
    if (k > 0) ptr => nmp_records(k)%r2
  end subroutine
  subroutine get_r3(pool, name, ptr, timelevel)
    type(mpas_pool_type), intent(in) :: pool
    character(len=*), intent(in) :: name
    real(kind=RKIND), pointer :: ptr(:,:,:)
    integer, intent(in), optional :: timelevel
    integer :: k
    k = nmp_find(pool, name)
    nullify(ptr)
    if (k > 0) ptr => nmp_records(k)%r3
  end subroutine
  subroutine get_i1(pool, name, ptr, timelevel)
    type(mpas_pool_type), intent(in) :: pool
    character(len=*), intent(in) :: name
    integer, pointer :: ptr(:)
    integer, intent(in), optional :: timelevel
    integer :: k
    k = nmp_find(pool, name)
    nullify(ptr)
    if (k > 0) ptr => nmp_records(k)%i1
  end subroutine
  subroutine get_c0(pool, name, ptr, timelevel)
    type(mpas_pool_type), intent(in) :: pool
    character(len=*), intent(in) :: name
    character(len=StrKIND), pointer :: ptr
    integer, intent(in), optional :: timelevel
    integer :: k
    k = nmp_find(pool, name)
    nullify(ptr)
    if (k > 0) ptr => nmp_records(k)%c0
  end subroutine

  integer function nmp_setting_index(name)
    character(len=*), intent(in) :: name
    integer :: k
    do k = 1, nmp_nsettings
      if (trim(nmp_settings(k)%name) == trim(name)) then
        nmp_setting_index = k
        return
      end if
    end do
    write(0, '(a)') 'nmp_glue_oracle: no config or dimension '//trim(name)
    stop 5
  end function
  subroutine config_i(pool, name, ptr)
    type(mpas_pool_type), intent(in) :: pool
    character(len=*), intent(in) :: name
    integer, pointer :: ptr
    ptr => nmp_settings(nmp_setting_index(name))%i
  end subroutine
  subroutine config_r(pool, name, ptr)
    type(mpas_pool_type), intent(in) :: pool
    character(len=*), intent(in) :: name
    real(kind=RKIND), pointer :: ptr
    ptr => nmp_settings(nmp_setting_index(name))%r
  end subroutine
  subroutine config_l(pool, name, ptr)
    type(mpas_pool_type), intent(in) :: pool
    character(len=*), intent(in) :: name
    logical, pointer :: ptr
    ptr => nmp_settings(nmp_setting_index(name))%l
  end subroutine
  subroutine config_c(pool, name, ptr)
    type(mpas_pool_type), intent(in) :: pool
    character(len=*), intent(in) :: name
    character(len=StrKIND), pointer :: ptr
    ptr => nmp_settings(nmp_setting_index(name))%c
  end subroutine
  subroutine mpas_pool_get_dimension(pool, name, ptr)
    type(mpas_pool_type), intent(in) :: pool
    character(len=*), intent(in) :: name
    integer, pointer :: ptr
    ptr => nmp_settings(nmp_setting_index(name))%i
  end subroutine

  subroutine nmp_load_settings(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    character(len=64) :: name
    character(len=1) :: kind
    character(len=StrKIND) :: value
    type(nmp_setting), pointer :: s
    open(newunit=u, file=path, status='old', action='read')
    do
      read(u, *, iostat=ios) name, kind, value
      if (ios /= 0) exit
      nmp_nsettings = nmp_nsettings + 1
      s => nmp_settings(nmp_nsettings)
      s%name = name
      s%kind = kind
      allocate(s%i, s%r, s%l, s%c)
      s%c = value
      select case (kind)
      case ('i')
        read(value, *) s%i
      case ('r')
        read(value, *) s%r
      case ('l')
        read(value, *) s%l
      case ('c')
        if (trim(value) == '-') s%c = ''
      end select
    end do
    close(u)
  end subroutine

  subroutine nmp_load_pools(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    integer(4) :: nlen, lb(3), ext(3), clen
    integer(1) :: kind, rank
    character(len=160) :: name
    type(nmp_record), pointer :: r
    open(newunit=u, file=path, access='stream', form='unformatted', status='old')
    do
      read(u, iostat=ios) nlen
      if (ios /= 0) exit
      name = ''
      read(u) name(1:nlen), kind, rank
      lb = 1
      ext = 1
      if (rank > 0) read(u) lb(1:rank), ext(1:rank)
      nmp_nrecords = nmp_nrecords + 1
      r => nmp_records(nmp_nrecords)
      r%name = name
      r%kind = kind
      r%rank = rank
      r%ext = ext
      if (kind == 4) then
        read(u) clen
        allocate(r%c0)
        r%c0 = ''
        if (clen > 0) read(u) r%c0(1:clen)
      else if (kind == 0) then
        if (rank /= 1) stop 6
        allocate(r%i1(ext(1)))
        read(u) r%i1
      else if (rank == 1) then
        allocate(r%r1(ext(1)))
        read(u) r%r1
      else if (rank == 2) then
        allocate(r%r2(ext(1), ext(2)))
        read(u) r%r2
      else
        allocate(r%r3(ext(1), ext(2), ext(3)))
        read(u) r%r3
      end if
    end do
    close(u)
  end subroutine

  subroutine nmp_dump_pools(path)
    character(len=*), intent(in) :: path
    integer :: u, k
    type(nmp_record), pointer :: r
    open(newunit=u, file=path, access='stream', form='unformatted', status='replace')
    do k = 1, nmp_nrecords
      r => nmp_records(k)
      write(u) int(len_trim(r%name), 4), trim(r%name), int(r%kind, 1), int(merge(0, r%rank, r%kind == 4), 1)
      if (r%kind /= 4) write(u) int(spread(1, 1, r%rank), 4), int(r%ext(1:r%rank), 4)
      if (r%kind == 4) then
        write(u) int(len_trim(r%c0), 4), trim(r%c0)
      else if (r%kind == 0) then
        write(u) r%i1
      else if (r%rank == 1) then
        write(u) r%r1
      else if (r%rank == 2) then
        write(u) r%r2
      else
        write(u) r%r3
      end if
    end do
    close(u)
  end subroutine
end module mpas_pool_routines

module mpas_timekeeping
  use mpas_kind_types
  use mpas_pool_routines, only: mpas_clock_type, nmp_settings, nmp_setting_index
  implicit none
  type mpas_timeinterval_type
    real(kind=RKIND) :: seconds = 0.
  end type
contains
  function mpas_get_clock_timestep(clock, ierr) result(interval)
    type(mpas_clock_type), intent(in) :: clock
    integer, intent(out), optional :: ierr
    type(mpas_timeinterval_type) :: interval
    interval%seconds = nmp_settings(nmp_setting_index('dt'))%r
    if (present(ierr)) ierr = 0
  end function
  subroutine mpas_get_timeInterval(interval, dt)
    type(mpas_timeinterval_type), intent(in) :: interval
    real(kind=RKIND), intent(out) :: dt
    dt = interval%seconds
  end subroutine
end module mpas_timekeeping

module mpas_timer
  implicit none
contains
  subroutine mpas_timer_start(name)
    character(len=*), intent(in) :: name
  end subroutine
  subroutine mpas_timer_stop(name)
    character(len=*), intent(in) :: name
  end subroutine
end module mpas_timer

module mpas_atmphys_manager
  use mpas_kind_types
  implicit none
  integer, public :: year, month, day
  real(kind=RKIND), public :: curr_julday
end module mpas_atmphys_manager

module mpas_atmphys_vars
  use mpas_kind_types
  use NoahmpIOVarType
  implicit none
  type(NoahmpIO_type) :: mpas_noahmp
  real(kind=RKIND) :: xice_threshold
end module mpas_atmphys_vars

module mpas_atmphys_utilities
  implicit none
contains
  subroutine physics_error_fatal(str)
    character(len=*), intent(in) :: str
    write(0, '(a)') trim(str)
    stop 3
  end subroutine
end module mpas_atmphys_utilities
