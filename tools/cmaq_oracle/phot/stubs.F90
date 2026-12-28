! What the unmodified photolysis sources USE, reduced to the parts they need.  Meteorology comes from the driver's
! arrays by CMAQ's own variable names; aerosol optics and convective cloud are inputs.  No radiation here.
module oracle_inputs
  implicit none
  integer, parameter :: n3 = 11, n2 = 5
  character(8) :: name3(n3) = [character(8) :: 'ZH', 'ZF', 'DENS', 'TA', 'PRES', 'QV', 'QC', 'QR', 'QG', 'QI', 'QS']
  real, allocatable :: in3(:, :, :), in_cfrac3(:, :), in_seaice(:), in_snow(:), in_aero(:, :, :, :), in_sub(:, :, :), &
                       in_part(:)
end module
module utilio_defn
  implicit none
  integer, parameter :: xstat1 = 1, xstat2 = 2, xstat3 = 3
  integer :: logdev = 6
contains
  subroutine m3exit(caller, jdate, jtime, msg, stat)
    character(*), intent(in) :: caller, msg
    integer, intent(in) :: jdate, jtime, stat
    write (*, *) 'M3EXIT ', trim(caller), ' ', trim(msg)
    stop 9
  end subroutine
  subroutine m3warn(caller, jdate, jtime, msg)
    character(*), intent(in) :: caller, msg
    integer, intent(in) :: jdate, jtime
    write (*, *) 'M3WARN ', trim(caller), ' ', trim(msg)
  end subroutine
  subroutine m3mesg(msg)
    character(*), intent(in) :: msg
    write (*, *) trim(msg)
  end subroutine
  subroutine m3parag(n, msgs)
    integer, intent(in) :: n
    character(*), intent(in) :: msgs(*)
  end subroutine
  subroutine log_message(unit, msg)
    integer, intent(in) :: unit
    character(*), intent(in) :: msg
  end subroutine
  integer function time2sec(t)
    integer, intent(in) :: t
    time2sec = 3600*(t/10000) + 60*mod(t/100, 100) + mod(t, 100)
  end function
  integer function sec2time(s)
    integer, intent(in) :: s
    sec2time = 10000*(s/3600) + 100*mod(s/60, 60) + mod(s, 60)
  end function
  logical function leap_year(year)
    integer, intent(in) :: year
    leap_year = mod(year, 4) == 0 .and. (mod(year, 100) /= 0 .or. mod(year, 400) == 0)
  end function
  real function yr2day(year)
    integer, intent(in) :: year
    if (leap_year(year)) then
      yr2day = 1.0/366.0
    else
      yr2day = 1.0/365.0
    end if
  end function
  subroutine nextime(jdate, jtime, dtime)  ! within one day
    integer, intent(inout) :: jdate, jtime
    integer, intent(in) :: dtime
    jtime = sec2time(time2sec(jtime) + time2sec(dtime))
    if (jtime >= 240000) stop 7
  end subroutine
  integer function secsdiff(d1, t1, d2, t2)  ! within one day
    integer, intent(in) :: d1, t1, d2, t2
    if (d1 /= d2) stop 6
    secsdiff = time2sec(t2) - time2sec(t1)
  end function
  character(24) function dt2str(jdate, jtime)
    integer, intent(in) :: jdate, jtime
    write (dt2str, '(i8,i7)') jdate, jtime
  end function
  integer function getefile(name, readonly, formatted, caller)
    character(*), intent(in) :: name, caller
    logical, intent(in) :: readonly, formatted
    character(512) :: path
    integer, save :: last = 70  ! the callers take a negative unit for an error
    call get_environment_variable(trim(name), path)
    last = last + 1
    getefile = last
    open (unit=last, file=trim(path), status='old', action='read')
  end function
  integer function index1(name, n, list)
    character(*), intent(in) :: name, list(*)
    integer, intent(in) :: n
    do index1 = 1, n
      if (name == list(index1)) return
    end do
    index1 = 0
  end function
end module
module runtime_vars
  use utilio_defn, only: logdev
  implicit none
  integer :: stdate, sttime, nlays_diag = 0, nwave = 0, ncols_x = 0, tstep_x = 0
  logical :: photdiag = .false.
  character(16) :: wave_env(100) = ' ', ctm_phot_1 = ' ', ctm_phot_2 = ' ', ctm_phot_3 = ' '
end module
module grid_conf
  integer :: ncols = 0, nrows = 1, nlays = 0, mype = 0
  real :: vgtop_gd = 1000.0
end module
module vgrd_defn
  use grid_conf, only: nlays
end module
module pcgrid_defn
  use grid_conf
  character(16) :: grid_cro_2d = 'GRID_CRO_2D'
end module
module lsm_mod
  integer :: n_lufrac = 20
  character(16) :: land_scheme = 'MODIS'
end module
module cgrid_spcs
  implicit none
  integer :: n_gc_spc = 2
  character(16) :: gc_spc(2) = [character(16) :: 'O3', 'NO2']
end module
module aero_data
  integer, parameter :: n_mode = 3
end module
module elmo_data
  real, allocatable :: elmo_aod_550(:, :), elmo_ext_550(:, :, :)
end module
module coupler_module
  logical :: mpas_diag = .false.
end module
module mio_module
  implicit none
  type file_def
    character(16) :: fname = 'CTM_OUT'
    integer :: nvars = 0
    character(120) :: vlist(1) = ' '
  end type
  type defs
    integer :: num_of_file_definitions = 1
    type(file_def) :: flist(1)
  end type
  type(defs) :: mio_outfile_def_info
  character(20) :: ctm_out_clock = ' '
contains
  subroutine mio_fwrite(file, name, caller, a, stamp)
    character(*), intent(in) :: file, name, caller, stamp
    real, intent(in) :: a(:)
  end subroutine
end module
module centralized_io_module
  use oracle_inputs
  implicit none
  private :: n2, n3, name3, in3, in_cfrac3, in_seaice, in_snow, in_aero, in_sub, in_part
  logical :: cfrac_3d_avail = .true., qg_avail = .true., qi_avail = .true., qc_avail = .true., has_seaice = .true.
  character(16) :: met_cro_3d = 'MET_CRO_3D'
  real, allocatable :: lat(:, :), lon(:, :), ht(:, :), lwmask(:, :), lufrac(:, :, :)
  interface interpolate_var
    module procedure get2, get3
  end interface
contains
  subroutine get2(name, jdate, jtime, a)
    character(*), intent(in) :: name
    integer, intent(in) :: jdate, jtime
    real, intent(out) :: a(:, :)
    select case (name)
    case ('SEAICE'); a(:, 1) = in_seaice
    case ('SNOCOV'); a(:, 1) = in_snow
    case ('CFRAC'); a = 0.0
    case default; write (*, *) name; stop 8
    end select
  end subroutine
  subroutine get3(name, jdate, jtime, a)
    character(*), intent(in) :: name
    integer, intent(in) :: jdate, jtime
    real, intent(out) :: a(:, :, :)
    integer :: i
    if (name == 'CFRAC_3D') then
      a(:, 1, :) = in_cfrac3
      return
    end if
    do i = 1, n3
      if (name == name3(i)) then
        a(:, 1, :) = in3(:, :, i)
        return
      end if
    end do
    write (*, *) name
    stop 8
  end subroutine
end module
module aero_photdata
  implicit none
  integer, parameter :: bands = 7
  real, allocatable :: aero_asym_fac(:, :), aero_exti_coef(:, :), aero_scat_coef(:, :), aero_abso_coef(:, :), &
                       aero_exti_550(:), aero_abso_550(:)
  logical :: calculate_ext_550 = .false.
contains
  subroutine init_aero_data()
    use grid_conf, only: nlays
    allocate (aero_asym_fac(nlays, bands), aero_exti_coef(nlays, bands), aero_scat_coef(nlays, bands), &
              aero_abso_coef(nlays, bands), aero_exti_550(nlays), aero_abso_550(nlays))
    aero_exti_550 = 0.0
    aero_abso_550 = 0.0
    aero_abso_coef = 0.0
  end subroutine
  subroutine get_aero_data(col, row, n, dens, cgrid)
    use oracle_inputs, only: in_aero
    integer, intent(in) :: col, row, n
    real, intent(in) :: dens(:, :, :)
    real, pointer :: cgrid(:, :, :, :)
    aero_exti_coef = in_aero(col, :, :, 1)
    aero_scat_coef = in_aero(col, :, :, 2)
    aero_asym_fac = in_aero(col, :, :, 3)
  end subroutine
end module
subroutine m3exit(caller, jdate, jtime, msg, stat)  ! GET_CSQY calls it without the module
  character(*), intent(in) :: caller, msg
  integer, intent(in) :: jdate, jtime, stat
  write (*, *) 'M3EXIT ', trim(caller), ' ', trim(msg)
  stop 9
end subroutine
