! WOOF-OPTIN: wrfchem_pnnl
! WRF-Chem's CBM-Z gas phase (WRF v4.8.1) for chem_opt = 7 (CBMZ_MOSAIC_4BIN) with emiss_opt = 4 (ECBMZ_MOSAIC),
! on one (i, j) column of 20 levels, in a fresh process per case and mode:
!   c  cbmz_driver (the mechanism by RODAS3, box by box),
!   e  cbmz_addemiss_anthro (the anthropogenic gas emissions),
!   i  cbmz_init_wrf_mixrats (the HCl start profile).
! module_cbmz.F and the solvers compile whole; cbmz_addemiss_anthro and cbmz_init_wrf_mixrats are extracted byte for
! byte by build.sh with their files' own declarations.
!
!   run_cbmz OUTDIR CASE MODE
!
! Writes OUTDIR/<mode>NNN/ (oracle_io): runtime (runtime_values.inc's order), the inputs, the outputs.
program run_cbmz
  use oracle_io
  use module_configure, only: grid_config_rec_type
  use module_state_description, only: num_chem, num_moist, num_emis_ant, p_qv, p_qc, cbmz_mosaic_4bin, &
      ecbmz_mosaic, p_o3, p_co, p_no, p_no2, p_so2, p_hcho, p_iso, p_ho, p_ho2, p_par, p_eth, p_isopo2
  use module_cbmz, only: cbmz_driver
  use module_cbmz_addemiss, only: cbmz_addemiss_anthro
  use module_cbmz_initmixrats, only: cbmz_init_wrf_mixrats
  implicit none
  integer, parameter :: nk = 20, kemit = 9, nlev = 22, ldrog = 17
  type(grid_config_rec_type) :: config_flags
  integer :: icase, ibuf(4096), nib, k, l, ktau
  real :: chem(1, nk, 1, num_chem), moist(1, nk, 1, num_moist), col(nk, nlev), vdrog3(1, nk, 1, ldrog)
  real :: emis_ant(1, kemit, 1, num_emis_ant), dt, gmt, ph(13), sun, t, p
  real(kind=8) :: curr_secs
  character(len=1024) :: root
  character(len=32) :: arg
  character(len=1) :: mode
  data ph / 1.8e-3, 3.0e-2, 0.5, 1.2, 0.15, 0.1, 4.0e-5, 3.0e-4, 4.0e-4, 2.0e-3, 3.0e-3, 3.0e-4, 2.0e-3 /

  call oracle_root(root)
  call get_command_argument(2, arg)
  read(arg, *) icase
  call get_command_argument(3, mode)
  config_flags%chem_opt = cbmz_mosaic_4bin
  config_flags%kemit = kemit
  dt = 60.0 * (1 + mod(icase, 4) * 4)
  gmt = mod(3.0 * icase, 24.0)
  sun = max(0.0, 1.0 - abs(gmt - 12.0) / 7.0)
  ktau = 3 + icase
  curr_secs = 600.d0 * icase
  chem = 0.0
  moist = 0.0
  vdrog3 = 0.0
  do k = 1, nk
    t = 298.0 - 2.5 * (k - 1) - 3.0 * mod(icase, 4)
    p = 1.0e5 - 4.0e3 * (k - 1)
    col(k, 1) = t
    col(k, 2) = p + 2.0e3
    col(k, 3) = t + 1.2
    col(k, 4) = p
    col(k, 5) = p / (287.0 * t)
    col(k, 6) = 60.0 + 30.0 * (k - 1)
    col(k, 7) = 30.0 + 60.0 * (k - 1) + 15.0 * (k - 1) * (k - 1) / 10.0
    col(k, 8) = 60.0 * (k - 1) + 15.0 * (k - 1) * (k - 1) / 10.0
    col(k, 9) = 1.0 / col(k, 5)
    col(k, 10:22) = ph * sun * (1.0 + 0.02 * k)
    moist(1, k, 1, p_qv) = 0.012 * (1.0 - 0.04 * (k - 1)) * (0.5 + 0.1 * mod(icase, 5))
    if (mod(k + icase, 7) == 0) moist(1, k, 1, p_qc) = 2.e-4
    ! CBM-Z's gases: a background spread over the species, then the main ones (ppmv)
    do l = 2, p_isopo2
      chem(1, k, 1, l) = 1.e-5 * (1 + mod(l * 7 + icase, 11)) / (1.0 + 0.1 * (k - 1))
    end do
    chem(1, k, 1, p_o3) = 0.03 + 0.002 * mod(icase, 9)
    chem(1, k, 1, p_co) = 0.12
    chem(1, k, 1, p_no) = 1.e-3 * mod(icase, 6) / (1.0 + 0.3 * (k - 1))
    chem(1, k, 1, p_no2) = 2.e-3 * (1 + mod(icase, 4)) / (1.0 + 0.3 * (k - 1))
    chem(1, k, 1, p_so2) = 1.e-3 * (1 + mod(icase, 3))
    chem(1, k, 1, p_hcho) = 1.5e-3
    chem(1, k, 1, p_iso) = 1.e-3 * mod(icase, 2)
    chem(1, k, 1, p_ho) = 1.e-7 * sun
    chem(1, k, 1, p_ho2) = 1.e-5 * sun
    chem(1, k, 1, p_par) = 1.e-2
    chem(1, k, 1, p_eth) = 1.e-3
  end do
  do l = 1, num_emis_ant
    do k = 1, kemit
      emis_ant(1, k, 1, l) = 0.02 * mod(l * 5 + k * 3 + icase, 13) / k
    end do
  end do
  write(arg, '(a, i3.3)') mode, icase
  call oracle_open(trim(arg))
  nib = 0
  call runtime_values()
  call oracle_put('runtime', ibuf(1:nib))
  call oracle_put('chem_in', chem(1, :, 1, :))
  call oracle_put('col', col)
  call oracle_put('fpar', (/ dt, dt, gmt, 9.81 /))
  call oracle_put('ipar', (/ ktau, ktau, 180, p_isopo2, kemit /))
  select case (mode)
  case ('c')
    call oracle_put('moist', moist(1, :, 1, :))
    call cbmz_driver(1, curr_secs, ktau, dt, ktau, dt, config_flags, gmt, 180, col(:, 1), moist, col(:, 2), &
                     col(:, 3), col(:, 4), chem, col(:, 5), col(:, 6), col(:, 7), col(:, 8), vdrog3, &
                     col(:, 10), col(:, 11), col(:, 12), col(:, 13), col(:, 14), col(:, 15), col(:, 16), &
                     col(:, 17), col(:, 18), col(:, 19), col(:, 20), col(:, 21), col(:, 22), &
                     1, 2, 1, 2, 1, nk + 1, 1, 1, 1, 1, 1, nk, 1, 1, 1, 1, 1, nk)
    call oracle_put('vdrog3', vdrog3(1, :, 1, :))
  case ('e')
    call oracle_put('emis_ant', emis_ant(1, :, 1, :))
    call cbmz_addemiss_anthro(1, dt, col(:, 6), config_flags, col(:, 5), chem, emis_ant, col(:, 9), &
                              1, 2, 1, 2, 1, nk + 1, 1, 1, 1, 1, 1, nk, 1, 1, 1, 1, 1, nk)
  case ('i')
    call cbmz_init_wrf_mixrats(config_flags, col(:, 8), 9.81, chem, p_isopo2, &
                               1, 2, 1, 2, 1, nk + 1, 1, 1, 1, 1, 1, nk, 1, 1, 1, 1, 1, nk)
  end select
  call oracle_put('chem_out', chem(1, :, 1, :))
  call oracle_close()

contains

  subroutine runtime_values()
    use module_state_description
    include 'runtime_values.inc'
  end subroutine runtime_values

  subroutine put_i(a, n)
    integer, intent(in) :: n
    integer, intent(in) :: a(n)
    ibuf(nib + 1:nib + n) = a
    nib = nib + n
  end subroutine put_i

end program run_cbmz
