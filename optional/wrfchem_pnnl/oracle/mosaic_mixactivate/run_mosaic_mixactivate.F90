! WOOF-OPTIN: wrfchem_pnnl
! mosaic_mixactivate (chem/module_mixactivate_wrappers.F, WRF v4.8.1) for chem_opt = 9 (CBMZ_MOSAIC_4BIN_AQ):
! WRF's own init_data_mosaic_asect, then the wrapper on one 20-level column of run_mosaic_driver's compositions.
! stub_mixactivate.F90's mixactivate writes what the wrapper hands it (MOSAIC's description and the bulk
! hygroscopicity); mixactivate itself is oracle/activate's.
!
!   run_mosaic_mixactivate OUTDIR CASE
program run_mosaic_mixactivate
  use oracle_io
  use module_configure, only: grid_config_rec_type
  use module_state_description, only: num_chem, num_moist, p_qv, p_qc, &
      p_sulf, p_hno3, p_hcl, p_nh3, p_n2o5, p_o3, p_so2, p_ho, cbmz_mosaic_4bin_aq
  use module_data_mosaic_asect
  use module_mosaic_driver, only: init_data_mosaic_asect
  use module_mixactivate_wrappers, only: mosaic_mixactivate
  implicit none
  integer, parameter :: nk = 20
  type(grid_config_rec_type) :: config_flags
  logical :: is_aerosol(num_chem)
  integer :: vbs_nbin(1), icase, ibuf(4096), nib
  real :: chem(1, nk, 1, num_chem), moist(1, nk, 1, num_moist), t_phy(1, nk, 1), p_phy(1, nk, 1), rho_phy(1, nk, 1)
  real :: dt, ddvel(1, 1, num_chem), f3(1, nk, 1), cld(1, nk, 1), cldo(1, nk, 1), qnd(1, nk, 1)
  real :: ccn(1, nk, 1, 6), nsource(1, nk, 1), qsrflx(1, 1, num_chem)
  character(len=1024) :: root
  character(len=32) :: arg

  call oracle_root(root)
  call get_command_argument(2, arg)
  read(arg, *) icase
  vbs_nbin(1) = 0
  config_flags%chem_opt = cbmz_mosaic_4bin_aq
  call init_data_mosaic_asect(1, config_flags, vbs_nbin, is_aerosol)
  call make_column(icase, dt)
  write(arg, '(a, i3.3)') 'm', icase
  call oracle_open(trim(arg))
  nib = 0
  call runtime_values()
  call oracle_put('runtime', ibuf(1:nib))
  call oracle_put('chem_in', chem(1, :, 1, :))
  f3 = 1.0; cld = 0.5; cldo = 0.2; qnd = 0.0; ddvel = 0.0
  call mosaic_mixactivate(1, 3, dt, config_flags, 1, rho_phy, t_phy, f3, cld, cldo, ddvel, f3, f3, p_phy, t_phy, &
                          f3, moist(:, :, :, p_qv), moist(:, :, :, p_qc), f3, qnd, .true., .false., chem, &
                          ccn(:, :, :, 1), ccn(:, :, :, 2), ccn(:, :, :, 3), ccn(:, :, :, 4), ccn(:, :, :, 5), &
                          ccn(:, :, :, 6), nsource, qsrflx, &
                          1, 2, 1, 2, 1, nk + 1, 1, 1, 1, 1, 1, nk, 1, 1, 1, 1, 1, nk)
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

  ! Case c: one of the box oracle's 14 compositions in WRF's units (ppmv gases, ug/kg aerosol, #/kg number),
  ! thinning with height, over a 20-level column (300 K and 1000 hPa at the bottom); dt 60, 300 or 900 s.
  subroutine make_column(c, dt)
    integer, intent(in) :: c
    real, intent(out) :: dt
    real :: ugm3(8, 4), gas(5), rhs(8), dts(3), t, p, rh, scale, rho, vol, num, qs
    integer :: icomp, k, isize, js
    integer :: lp(8)
    data rhs / 0.20, 0.62, 0.70, 0.76, 0.85, 0.93, 0.97, 0.45 /
    data dts / 300.0, 60.0, 900.0 /
    icomp = mod(c - 1, 14) + 1
    dt = dts(mod((c - 1) / 14, 3) + 1)
    call composition(icomp, ugm3, gas)
    if (icomp == 7 .or. icomp == 8) gas(1) = gas(1) * 100.0
    chem = 0.0
    moist = 0.0
    do k = 1, nk
      t = 300.0 - 3.0 * (k - 1) - 2.0 * mod(c, 5)
      p = 1.0e5 - 4.2e3 * (k - 1)
      rh = rhs(mod(k + c, 8) + 1)
      rho = p / (287.0 * t)
      scale = 1.0 / (1.0 + 0.15 * (k - 1))
      t_phy(1, k, 1) = t; p_phy(1, k, 1) = p; rho_phy(1, k, 1) = rho
      qs = 0.622 * 611.2 * exp(17.67 * (t - 273.15) / (t - 29.65)) / p
      moist(1, k, 1, p_qv) = rh * qs
      if (rh > 0.96) moist(1, k, 1, p_qc) = 1.e-4
      chem(1, k, 1, p_sulf) = gas(1) * 1.e-3 * scale; chem(1, k, 1, p_hno3) = gas(2) * 1.e-3 * scale
      chem(1, k, 1, p_hcl) = gas(3) * 1.e-3 * scale; chem(1, k, 1, p_nh3) = gas(4) * 1.e-3 * scale
      chem(1, k, 1, p_n2o5) = gas(5) * 1.e-3 * scale; chem(1, k, 1, p_o3) = 0.04
      chem(1, k, 1, p_so2) = 2.e-3 * scale; chem(1, k, 1, p_ho) = 1.e-7
      do isize = 1, 4
        lp = (/ lptr_so4_aer(isize, 1, 1), lptr_no3_aer(isize, 1, 1), lptr_cl_aer(isize, 1, 1), &
                lptr_nh4_aer(isize, 1, 1), lptr_na_aer(isize, 1, 1), lptr_oin_aer(isize, 1, 1), &
                lptr_oc_aer(isize, 1, 1), lptr_bc_aer(isize, 1, 1) /)
        vol = 0.0
        do js = 1, 8
          chem(1, k, 1, lp(js)) = ugm3(js, isize) * scale / rho
          vol = vol + ugm3(js, isize) * scale * 1.e-12 / 1.8
        end do
        num = 0.0
        if (vol > 0.0) num = vol / (0.5236 * dcen_sect(isize, 1) * dcen_sect(isize, 1) * dcen_sect(isize, 1))
        chem(1, k, 1, numptr_aer(isize, 1, 1)) = num * 1.e6 / rho
        if (mod(k + isize, 2) == 1) chem(1, k, 1, hyswptr_aer(isize, 1)) = 0.5 * ugm3(1, isize) * scale / rho
      end do
    end do
  end subroutine make_column

  subroutine composition(icomp, ugm3, gas)
    integer, intent(in) :: icomp
    real, intent(out) :: ugm3(8, 4), gas(5)
    ugm3 = 0.0
    gas = 0.0
    include 'compositions.inc'
  end subroutine composition

end program run_mosaic_mixactivate
