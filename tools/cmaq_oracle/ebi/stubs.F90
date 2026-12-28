! What the unmodified EBI sources USE, reduced to the parts they need: grid sizes, species lists taken from the
! mechanism's own SPECIES_LIST, inputs set by the driver.  No chemistry here.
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
  integer function time2sec(t)
    integer, intent(in) :: t
    time2sec = 3600*(t/10000) + 60*mod(t/100, 100) + mod(t, 100)
  end function
  integer function sec2time(s)
    integer, intent(in) :: s
    sec2time = 10000*(s/3600) + 100*mod(s/60, 60) + mod(s, 60)
  end function
  subroutine nextime(jdate, jtime, dtime)
    integer, intent(inout) :: jdate, jtime
    integer, intent(in) :: dtime
  end subroutine
  integer function junit()
    junit = 77
  end function
end module
module runtime_vars
  use utilio_defn, only: logdev
end module
module hgrd_defn
  integer :: ncols = 0, nrows = 1, mype = 0
end module
module vgrd_defn
  integer :: nlays = 1
end module
module cgrid_spcs
  implicit none
  integer :: nspcsd, n_gc_spc, n_ae_spc, n_nr_spc = 0, n_tr_spc = 0
  integer :: gc_strt = 1, ae_strt, nr_strt = 1, tr_strt = 1
  character(16), allocatable :: gc_spc(:), ae_spc(:), nr_spc(:), tr_spc(:)
  real, allocatable :: gc_molwt(:), ae_molwt(:), nr_molwt(:), tr_molwt(:)
end module
module aerosol_chemistry
  real, allocatable :: khetero(:, :, :, :)
contains
  subroutine hetchem_rates(ta, pres, qv, cgrid, dens)
    real, intent(in) :: ta(:, :, :), pres(:, :, :), qv(:, :, :), dens(:, :, :)
    real, pointer :: cgrid(:, :, :, :)
  end subroutine
end module
subroutine hetchem_update_aero(cgrid)
  real, pointer :: cgrid(:, :, :, :)
end subroutine
module phot_mod
  real, allocatable :: rj(:, :, :, :)
contains
  subroutine init_phot_shared()
  end subroutine
end module
module pa_defn
  logical :: lirr = .false.
end module
module pa_irr_clt
contains
  subroutine pa_irr_ckcells(flag)
    logical, intent(out) :: flag(:, :, :)
    flag = .false.
  end subroutine
  subroutine pa_irr_cellendf(c, r, l)
    integer, intent(in) :: c, r, l
  end subroutine
end module
module pa_irr_module
contains
  subroutine pa_irr(start, rk, conc, dt)
    logical, intent(in) :: start
    real(8), intent(in) :: rk(:), conc(:), dt
  end subroutine
end module
module degrade_routines
  integer :: n_react = 0, deg_lay, deg_row, deg_col, sa_degrade_step
  integer :: rxtant_map(1) = 0
contains
  ! None of DEGRADE_PARAMETERS.F's 34 tracers is a CRACMM2 species, so the real routine returns false too.
  subroutine find_degraded(jdate, jtime, call_degrade)
    integer, intent(in) :: jdate, jtime
    logical, intent(out) :: call_degrade
    call_degrade = .false.
  end subroutine
  subroutine init_degrade(y, t, d, p, q, rj, jdate, jtime)
    real(8) :: y(:), rj(:)
    real :: t, d, p, q
    integer :: jdate, jtime
  end subroutine
  subroutine degrade(y, dt, jdate, jtime)
    real(8) :: y(:), dt
    integer :: jdate, jtime
  end subroutine
  subroutine final_degrade(y)
    real(8) :: y(:)
  end subroutine
end module
module centralized_io_module
  implicit none
  real, allocatable :: ocean(:, :), szone(:, :)
  real, allocatable :: in_ice(:, :), in_ta(:, :, :), in_qv(:, :, :), in_dens(:, :, :), in_pres(:, :, :)
  interface interpolate_var
    module procedure get2, get3
  end interface
contains
  subroutine get2(name, jdate, jtime, a)
    character(*), intent(in) :: name
    integer, intent(in) :: jdate, jtime
    real, intent(out) :: a(:, :)
    a = in_ice
  end subroutine
  subroutine get3(name, jdate, jtime, a)
    character(*), intent(in) :: name
    integer, intent(in) :: jdate, jtime
    real, intent(out) :: a(:, :, :)
    select case (name)
    case ('TA'); a = in_ta
    case ('QV'); a = in_qv
    case ('DENS'); a = in_dens
    case ('PRES'); a = in_pres
    case default; stop 8
    end select
  end subroutine
end module
