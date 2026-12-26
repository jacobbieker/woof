! WOOF-OPTIN: wrfchem_pnnl
! MOSAIC v1's column step (WRF v4.8.1) for chem_opt = 7 (CBMZ_MOSAIC_4BIN): for one (i, j), what
! mosaic_aerchem_driver runs between its two mapaer_tofrom_host calls -- aerchemistry (mosaic and move_sections on
! every level), mosaic_newnuc_1clm, mosaic_coag_1clm -- after WRF's own init_data_mosaic_asect (and so
! init_data_mosaic_ptr), extracted byte for byte from chem/module_mosaic_driver.F by build.sh.
!
!   run_mosaic_column OUTDIR COLUMN     one column, in a fresh process
!
! The driver's per-call settings are those mosaic_aerchem_driver makes: nsubareas = 1, the print flags at its
! debug level, glysoa_param off for this package, newnuc and coag on.  The column's mixing ratios are built with
! + - * / only (the fixture holds them); levels 1..nk carry what mapaer_tofrom_host puts in rsub(:, k, 1),
! afracsubarea, cairclm, ptotclm and relhumclm (within aboxtest_min_relhum and aboxtest_max_relhum).
!
! Writes OUTDIR/cNNN/ (oracle_io): setup_i, setup_f (setup_fields.inc, the kernel's order), rsub_in (ltot2, nk), clm
! (3, nk), dtchem, n2o5 (the namelist's n2o5_hetchem), then rsub_out (ltot2, nk) and istat (newnuc's, coag's).
program run_mosaic_column
  use oracle_io
  use module_configure, only: grid_config_rec_type
  use module_state_description, only: num_chem
  use module_data_mosaic_aero, only: nbin_a
  use module_data_mosaic_asect
  use module_data_mosaic_other
  use module_data_mosaic_therm
  use module_mosaic_therm, only: aerchemistry
  use module_mosaic_newnuc, only: mosaic_newnuc_1clm
  use module_mosaic_coag, only: mosaic_coag_1clm
  use mosaic_driver_init, only: init_data_mosaic_asect
  implicit none
  integer, parameter :: nk = 20
  type(grid_config_rec_type) :: config_flags
  logical :: is_aerosol(num_chem)
  integer :: vbs_nbin(1), icol, istat_newnuc, istat_coag, nl, k
  integer :: ibuf(16384), nib, nfb
  real :: fbuf(4096)
  real :: rsub0(l2maxd, kmaxd, nsubareamaxd), clm(3, nk), dt
  real :: phaer(nk, 4)
  real, allocatable :: rin(:, :)
  character(len=1024) :: root
  character(len=32) :: arg

  call oracle_root(root)
  call get_command_argument(2, arg)
  read(arg, *) icol
  vbs_nbin(1) = 0
  config_flags%n2o5_hetchem = mod(icol - 1, 3)
  call init_data_mosaic_asect(1, config_flags, vbs_nbin, is_aerosol)
  ! mosaic_aerchem_driver, every call
  iprint_mosaic_fe1 = 1
  iprint_mosaic_perform_stats = 0
  iprint_mosaic_diag1 = 0
  iprint_mosaic_input_ok = 0
  glysoa_param = glysoa_param_off
  nsubareas = 1
  ncorecnt = 1
  nl = ltot2
  allocate(rin(nl, nk))
  call make_column(icol, rin, clm, dt)
  ! mapaer_tofrom_host(0, ...)
  rsub(:, :, :) = 0.0
  cairclm(:) = 0.0
  ptotclm(:) = 0.0
  afracsubarea(:, :) = 0.0
  relhumclm(:) = aboxtest_min_relhum
  do k = 1, nk
    rsub(1:nl, k, 1) = rin(:, k)
    afracsubarea(k, 1) = 1.0
    cairclm(k) = clm(1, k); ptotclm(k) = clm(2, k); relhumclm(k) = clm(3, k)
  end do
  rsub0(:, :, :) = rsub(:, :, :)
  nib = 0; nfb = 0
  include 'setup_fields.inc'
  write(arg, '(a, i3.3)') 'c', icol
  call oracle_open(trim(arg))
  call oracle_put('setup_i', ibuf(1:nib))
  call oracle_put('setup_f', fbuf(1:nfb))
  call oracle_put('rsub_in', rin)
  call oracle_put('clm', clm)
  call oracle_put('dtchem', dt)
  call oracle_put('n2o5', config_flags%n2o5_hetchem)
  call aerchemistry(1, 1, 1, nk, dt, 0, vbs_nbin, phaer(:, 1), phaer(:, 2), phaer(:, 3), phaer(:, 4), 1, nk, &
                    config_flags%mozart_ph_diag)
  istat_newnuc = 0; istat_coag = 0
  call mosaic_newnuc_1clm(istat_newnuc, 1, 1, 1, nk, 110, dt, dt, rsub0, 1, 1, 1, 1, 1, 1, 1, 1, nk)
  call mosaic_coag_1clm(istat_coag, 1, 1, 1, nk, 110, dt, dt, 1, 1, 1, 1, 1, 1, 1, 1, nk)
  call oracle_put('rsub_out', rsub(1:nl, 1:nk, 1))
  call oracle_put('istat', (/ istat_newnuc, istat_coag /))
  call oracle_close()

contains

  subroutine put_i(a, n)
    integer, intent(in) :: n
    integer, intent(in) :: a(n)
    ibuf(nib + 1:nib + n) = a
    nib = nib + n
  end subroutine put_i

  subroutine put_f(a, n)
    integer, intent(in) :: n
    real, intent(in) :: a(n)
    fbuf(nfb + 1:nfb + n) = a
    nfb = nfb + n
  end subroutine put_f

  subroutine put_d(a, n)
    integer, intent(in) :: n
    real(kind=8), intent(in) :: a(n)
    error stop 'run_mosaic_column: no binary64 setup field expected'
  end subroutine put_d

  ! Column c: one of 14 compositions (run_mosaic.F90's box profiles), scaled down with height; relative
  ! humidity, temperature and pressure varying over the levels; time step 60, 300 or 900 s.
  subroutine make_column(c, r, clm, dt)
    integer, intent(in) :: c
    real, intent(out) :: r(:, :), clm(3, nk), dt
    real :: ugm3(8, 4), mw(8), gas(5), rhs(8), dts(3), t, p, rh, cair, conv, vol, num, scale
    integer :: icomp, k, isize, js, l
    integer :: lp(8)
    data rhs / 0.20, 0.62, 0.70, 0.76, 0.85, 0.93, 0.97, 0.45 /
    data dts / 300.0, 60.0, 900.0 /
    data mw / 96.0, 62.0, 35.5, 18.0, 23.0, 1.0, 1.0, 1.0 /
    icomp = mod(c - 1, 14) + 1
    dt = dts(mod((c - 1) / 14, 3) + 1)
    call composition(icomp, ugm3, gas)
    ! near-clean and aerosol-free columns: sulfuric acid enough for new particles aloft (Wexler's threshold)
    if (icomp == 7 .or. icomp == 8) gas(1) = gas(1) * 100.0
    r = 0.0
    do k = 1, nk
      t = 300.0 - 3.0 * (k - 1) - 2.0 * mod(c, 5)
      p = 1.0e6 - 4.2e4 * (k - 1)
      rh = rhs(mod(k + c, 8) + 1)
      cair = p / (8.314e7 * t)
      conv = cair * 1.e6 * 1.e9
      scale = 1.0 / (1.0 + 0.15 * (k - 1))
      r(kh2so4, k) = gas(1) * 1.e-9 * scale; r(khno3, k) = gas(2) * 1.e-9 * scale
      r(khcl, k) = gas(3) * 1.e-9 * scale; r(knh3, k) = gas(4) * 1.e-9 * scale
      r(kn2o5, k) = gas(5) * 1.e-9 * scale; r(ko3, k) = 40.e-9
      r(kso2, k) = 2.e-9 * scale; r(kh2o2, k) = 1.e-9; r(khcho, k) = 1.5e-9 * scale; r(koh, k) = 1.e-13
      r(kho2, k) = 1.e-11; r(kno3, k) = 1.e-12; r(kno, k) = 0.5e-9 * scale; r(kno2, k) = 3.e-9 * scale
      r(khono, k) = 1.e-11; r(kpan, k) = 0.3e-9
      do isize = 1, 4
        lp = (/ lptr_so4_aer(isize, 1, 1), lptr_no3_aer(isize, 1, 1), lptr_cl_aer(isize, 1, 1), &
                lptr_nh4_aer(isize, 1, 1), lptr_na_aer(isize, 1, 1), lptr_oin_aer(isize, 1, 1), &
                lptr_oc_aer(isize, 1, 1), lptr_bc_aer(isize, 1, 1) /)
        vol = 0.0
        do js = 1, 8
          r(lp(js), k) = ugm3(js, isize) * scale * 1.e3 / mw(js) / conv
          vol = vol + ugm3(js, isize) * scale * 1.e-12 / 1.8
        end do
        num = 0.0
        if (vol > 0.0) num = vol / (0.5236 * dcen_sect(isize, 1) * dcen_sect(isize, 1) * dcen_sect(isize, 1))
        l = hyswptr_aer(isize, 1)
        if (mod(k + isize, 2) == 1) r(l, k) = 1.e-9
        r(numptr_aer(isize, 1, 1), k) = num / cair
      end do
      r(ktemp, k) = t
      r(kh2o, k) = rh * 3168.0 / (p * 0.1)
      clm(1, k) = cair; clm(2, k) = p; clm(3, k) = rh
    end do
  end subroutine make_column

  subroutine composition(icomp, ugm3, gas)
    integer, intent(in) :: icomp
    real, intent(out) :: ugm3(8, 4), gas(5)
    ugm3 = 0.0
    gas = 0.0
    include 'compositions.inc'
  end subroutine composition

end program run_mosaic_column
