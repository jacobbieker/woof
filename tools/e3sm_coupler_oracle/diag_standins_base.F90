! Stand-ins for the E3SM v3.2.0 coupler modules seq_diag_mct reaches
! (driver-mct/main/seq_diag_mct.F90) that do not need MCT (see
! diag_standins.F90).
!
! None of them does arithmetic. shr_sys_abort stops the oracle (status 7)
! with its message; shr_mpi_sum on one task is the task's own array (what
! mpi-serial's reduction copies); the coupler's log is a unit the driver
! opens; the clock is the date the driver sets; infodata holds the two grid
! names seq_diag_atm_mct reads; the BGC budgets, the land-ice getters and the
! reproducible sum are named in seq_diag_mct's use statements and not reached
! here.

module shr_sys_mod
  implicit none
  private
  public :: shr_sys_abort, shr_sys_flush
contains
  subroutine shr_sys_abort(string)
    character(*), optional, intent(in) :: string
    if (present(string)) then
      write(0, '(a)') 'shr_sys_abort: '//trim(string)
    else
      write(0, '(a)') 'shr_sys_abort'
    end if
    error stop 7
  end subroutine shr_sys_abort

  subroutine shr_sys_flush(unit)
    integer, intent(in) :: unit
    flush(unit)
  end subroutine shr_sys_flush
end module shr_sys_mod

! one task: a reduction is the task's own value
module shr_mpi_mod
  use shr_kind_mod, only: r8 => SHR_KIND_R8
  implicit none
  private
  public :: shr_mpi_max, shr_mpi_sum
  interface shr_mpi_max
    module procedure max_r8
  end interface shr_mpi_max
  interface shr_mpi_sum
    module procedure sum_r3
  end interface shr_mpi_sum
contains
  subroutine max_r8(lvalue, gvalue, comm, string, all)
    real(r8), intent(in) :: lvalue
    real(r8), intent(out) :: gvalue
    integer, intent(in) :: comm
    character(*), optional, intent(in) :: string
    logical, optional, intent(in) :: all
    gvalue = lvalue
  end subroutine max_r8

  subroutine sum_r3(lvec, gvec, comm, string, all)
    real(r8), intent(in) :: lvec(:,:,:)
    real(r8), intent(out) :: gvec(:,:,:)
    integer, intent(in) :: comm
    character(*), optional, intent(in) :: string
    logical, optional, intent(in) :: all
    gvec = lvec
  end subroutine sum_r3
end module shr_mpi_mod

module shr_log_mod
  implicit none
  integer, public :: shr_log_unit = 6
end module shr_log_mod

! the clock: the date the driver sets
module esmf
  implicit none
  private
  public :: ESMF_Clock
  type ESMF_Clock
    integer :: yr = 1, mon = 1, day = 1, tod = 0
  end type ESMF_Clock
end module esmf

module seq_timemgr_mod
  use esmf, only: ESMF_Clock
  implicit none
  private
  public :: seq_timemgr_EClockGetData
contains
  subroutine seq_timemgr_EClockGetData(EClock, curr_yr, curr_mon, curr_day, curr_tod)
    type(ESMF_Clock), intent(in) :: EClock
    integer, optional, intent(out) :: curr_yr, curr_mon, curr_day, curr_tod
    if (present(curr_yr)) curr_yr = EClock % yr
    if (present(curr_mon)) curr_mon = EClock % mon
    if (present(curr_day)) curr_day = EClock % day
    if (present(curr_tod)) curr_tod = EClock % tod
  end subroutine seq_timemgr_EClockGetData
end module seq_timemgr_mod

! the coupler's ID, its log (a unit the driver opens) and its one task
module seq_comm_mct
  implicit none
  private
  integer, parameter, public :: CPLID = 1
  integer, public :: logunit = 0
  public :: seq_comm_setptrs, seq_comm_clean
contains
  subroutine seq_comm_setptrs(ID, mpicom, iam)
    integer, intent(in) :: ID
    integer, optional, intent(out) :: mpicom, iam
    if (present(mpicom)) mpicom = 0
    if (present(iam)) iam = 0
  end subroutine seq_comm_setptrs

  subroutine seq_comm_clean()
  end subroutine seq_comm_clean
end module seq_comm_mct

! the two grid names seq_diag_atm_mct reads
module seq_infodata_mod
  use shr_kind_mod, only: CL => SHR_KIND_CL
  implicit none
  private
  public :: seq_infodata_type, seq_infodata_GetData
  type seq_infodata_type
    character(CL) :: atm_gnam = 'atm'
    character(CL) :: lnd_gnam = 'lnd'
  end type seq_infodata_type
contains
  subroutine seq_infodata_GetData(infodata, lnd_gnam, atm_gnam)
    type(seq_infodata_type), intent(in) :: infodata
    character(len=*), optional, intent(out) :: lnd_gnam, atm_gnam
    if (present(lnd_gnam)) lnd_gnam = infodata % lnd_gnam
    if (present(atm_gnam)) atm_gnam = infodata % atm_gnam
  end subroutine seq_infodata_GetData
end module seq_infodata_mod

module shr_reprosum_mod
  implicit none
  private
  public :: shr_reprosum_calc
contains
  subroutine shr_reprosum_calc()
    error stop 8
  end subroutine shr_reprosum_calc
end module shr_reprosum_mod

module seq_diagBGC_mct
  use esmf, only: ESMF_Clock
  implicit none
  private
  public :: seq_diagBGC_preprint_mct, seq_diagBGC_print_mct
contains
  subroutine seq_diagBGC_preprint_mct()
    error stop 8
  end subroutine seq_diagBGC_preprint_mct

  subroutine seq_diagBGC_print_mct(EClock, ip, plev)
    type(ESMF_Clock), intent(in) :: EClock
    integer, intent(in) :: ip, plev
    error stop 8
  end subroutine seq_diagBGC_print_mct
end module seq_diagBGC_mct

module prep_glc_mod
  implicit none
  private
  public :: prep_glc_get_l2gacc_lx_cnt_avg
contains
  integer function prep_glc_get_l2gacc_lx_cnt_avg()
    prep_glc_get_l2gacc_lx_cnt_avg = 0
    error stop 8
  end function prep_glc_get_l2gacc_lx_cnt_avg
end module prep_glc_mod

module glc_elevclass_mod
  implicit none
  private
  public :: glc_get_num_elevation_classes
contains
  integer function glc_get_num_elevation_classes()
    glc_get_num_elevation_classes = 0
    error stop 8
  end function glc_get_num_elevation_classes
end module glc_elevclass_mod
