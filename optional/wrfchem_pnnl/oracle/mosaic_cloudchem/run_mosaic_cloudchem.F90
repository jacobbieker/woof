! WOOF-OPTIN: wrfchem_pnnl
! mosaic_cloudchem_driver (chem/module_mosaic_cloudchem.F, WRF v4.8.1) for chem_opt = 9 (CBMZ_MOSAIC_4BIN_AQ): WRF's
! own init_data_mosaic_asect, then the cloud chemistry on one 20-level column of run_mosaic_driver's compositions,
! with a cloud on some levels (cloud water, cloud fraction, cloud-borne aerosol a share of the interstitial), the
! photolysis rate of NO2 and a chem time step from the case number; then (mode c) mosaic_cloudchem_driver or (mode w)
! wetscav_cbmz_mosaic with the column's rain, snow and graupel fluxes and cloud-water sink.
!
!   run_mosaic_cloudchem OUTDIR CASE MODE
program run_mosaic_cloudchem
  use oracle_io
  use module_configure, only: grid_config_rec_type
  use module_state_description, only: num_chem, num_moist, p_qv, p_qc, &
      p_sulf, p_hno3, p_hcl, p_nh3, p_n2o5, p_o3, p_so2, p_ho, p_h2o2, cbmz_mosaic_4bin_aq
  use module_data_mosaic_asect
  use module_mosaic_driver, only: init_data_mosaic_asect
  use module_mosaic_cloudchem, only: mosaic_cloudchem_driver
  use module_mosaic_wetscav, only: wetscav_cbmz_mosaic
  use module_dep_simple, only: dep_is_aerosol => is_aerosol
  implicit none
  integer, parameter :: nk = 20, ngas = 54
  type(grid_config_rec_type) :: config_flags
  logical :: is_aerosol(num_chem)
  integer :: vbs_nbin(1), icase, ibuf(4096), nib, k, l, isize, ktau
  real :: chem(1, nk, 1, num_chem), moist(1, nk, 1, num_moist), t_phy(1, nk, 1), p_phy(1, nk, 1), rho_phy(1, nk, 1)
  real :: dt, alt(1, nk, 1), cldfra(1, nk, 1), ph_no2(1, nk, 1), ph_cw(1, nk, 1), gas_aqfrac(1, nk, 1, ngas), share
  character(len=1024) :: root
  character(len=32) :: arg
  character(len=1) :: mode
  real :: chemw(1, nk + 1, 1, num_chem), colw(1, nk + 1, 1, 12), aqw(1, nk + 1, 1, ngas), qsrflx(1, 1, num_chem)

  call oracle_root(root)
  call get_command_argument(2, arg)
  read(arg, *) icase
  call get_command_argument(3, mode)
  vbs_nbin(1) = 0
  config_flags%chem_opt = cbmz_mosaic_4bin_aq
  config_flags%phot_opt = 3           ! Fast-TUV, WOOF's
  config_flags%gaschem_onoff = 1
  call init_data_mosaic_asect(1, config_flags, vbs_nbin, is_aerosol)
  dep_is_aerosol = is_aerosol
  call make_column(icase, dt)
  ! the cloud: levels 4 .. 4 + mod(case, 6) (none for case 7, 14, ...), cloud water 0.05-0.5 g/kg, the cloud-borne
  ! aerosol a share of the interstitial; some cases carry H2O2 and SO2 enough to make sulfate
  share = 0.2 + 0.1 * mod(icase, 5)
  cldfra = 0.0
  do k = 1, nk
    alt(1, k, 1) = 1.0 / rho_phy(1, k, 1)
    ph_no2(1, k, 1) = 0.004 * real(mod(icase, 4)) / 3.0
    moist(1, k, 1, p_qc) = 0.0
    if (mod(icase, 7) /= 0 .and. k >= 4 .and. k <= 4 + mod(icase, 6)) then
      moist(1, k, 1, p_qc) = 5.e-5 * (1 + mod(icase + k, 10))
      cldfra(1, k, 1) = 0.3 + 0.1 * mod(icase + k, 8)
      do isize = 1, nsize_aer(1)
        do l = 1, ncomp_aer(1)
          if (massptr_aer(l, isize, 1, cw_phase) >= 2) chem(1, k, 1, massptr_aer(l, isize, 1, cw_phase)) = &
              share * chem(1, k, 1, massptr_aer(l, isize, 1, ai_phase))
        end do
        chem(1, k, 1, numptr_aer(isize, 1, cw_phase)) = share * chem(1, k, 1, numptr_aer(isize, 1, ai_phase))
      end do
    end if
    if (mod(icase, 3) == 1) then
      chem(1, k, 1, p_h2o2) = 1.e-3
      chem(1, k, 1, p_so2) = 5.e-3
    end if
  end do
  ktau = 4 + icase
  write(arg, '(a, a, i3.3)') mode, '', icase
  call oracle_open(trim(arg))
  nib = 0
  call runtime_values()
  call oracle_put('runtime', ibuf(1:nib))
  if (mode == 'c') then
    call oracle_put('chem_in', chem(1, :, 1, :))
    call oracle_put('moist', moist(1, :, 1, :))
    call oracle_put('cols', reshape((/ p_phy(1, :, 1), t_phy(1, :, 1), rho_phy(1, :, 1), alt(1, :, 1), &
                                       cldfra(1, :, 1), ph_no2(1, :, 1) /), (/ nk, 6 /)))
    call oracle_put('dt_ktau', (/ dt, real(ktau) /))
    ph_cw = -7.0
    gas_aqfrac = -7.0
    call mosaic_cloudchem_driver(1, ktau, ktau, dt, config_flags, p_phy, t_phy, rho_phy, alt, cldfra, ph_no2, &
                                 moist, chem, ph_cw, gas_aqfrac, ngas, &
                                 1, 2, 1, 2, 1, nk + 1, 1, 1, 1, 1, 1, nk, 1, 1, 1, 1, 1, nk)
    call oracle_put('chem_out', chem(1, :, 1, :))
    call oracle_put('ph_cw', ph_cw(1, :, 1))
    call oracle_put('gas_aqfrac', gas_aqfrac(1, :, 1, :))
  else
    ! the column on nk + 1 memory levels (p8w and t8w on the interfaces, the top level a spare), rain from the
    ! cloud down with a snow/graupel share in the colder cases, the cloud water sink in the cloud
    chemw = 0.0
    chemw(1, 1:nk, 1, :) = chem(1, :, 1, :)
    colw = 0.0
    do k = 1, nk
      colw(1, k, 1, 1) = alt(1, k, 1)
      colw(1, k, 1, 2) = t_phy(1, k, 1)
      colw(1, k, 1, 5) = p_phy(1, k, 1)
      colw(1, k, 1, 6) = rho_phy(1, k, 1)
      colw(1, k, 1, 7) = cldfra(1, k, 1)
      if (cldfra(1, k, 1) > 0.0) colw(1, k, 1, 8) = 1.e-4 * (1 + mod(icase + k, 5))
      if (k <= 4 + mod(icase, 6) .and. mod(icase, 7) /= 0) then
        colw(1, k, 1, 9) = 2.e-4 * (1 + mod(icase, 4))
        if (mod(icase, 4) == 2) colw(1, k, 1, 10) = 5.e-5
        if (mod(icase, 4) == 3) colw(1, k, 1, 11) = 8.e-5
        if (mod(icase, 5) == 4) colw(1, k, 1, 12) = 6.e-5
      end if
    end do
    do k = 1, nk + 1
      colw(1, k, 1, 3) = 1.0e5 - 4.2e3 * (k - 1.5)
      colw(1, k, 1, 4) = 300.0 - 3.0 * (k - 1.5)
    end do
    colw(1, 1, 1, 3) = 1.0e5 + 2.1e3
    do l = 1, ngas
      do k = 1, nk + 1
        aqw(1, k, 1, l) = 0.0
        if (cldfra(1, min(k, nk), 1) > 0.0) aqw(1, k, 1, l) = 0.1 * mod(l + k + icase, 10)
      end do
    end do
    call oracle_put('chem_in', chemw(1, :, 1, :))
    call oracle_put('cols', colw(1, :, 1, :))
    call oracle_put('gas_aqfrac', aqw(1, :, 1, :))
    call oracle_put('dt_ktau', (/ dt, dt, real(ktau) /))
    qsrflx = -7.0
    call wetscav_cbmz_mosaic(1, ktau, dt, ktau, config_flags, dt, colw(:, :, :, 1), colw(:, :, :, 2), &
                             colw(:, :, :, 3), colw(:, :, :, 4), colw(:, :, :, 5), chemw, colw(:, :, :, 6), &
                             colw(:, :, :, 7), colw(:, :, :, 8), colw(:, :, :, 9), colw(:, :, :, 10), &
                             colw(:, :, :, 11), colw(:, :, :, 12), qsrflx, aqw, ngas, &
                             1, 2, 1, 2, 1, nk + 1, 1, 1, 1, 1, 1, nk + 1, 1, 1, 1, 1, 1, nk)
    call oracle_put('chem_out', chemw(1, :, 1, :))
    call oracle_put('qsrflx', qsrflx(1, 1, :))
  end if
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

end program run_mosaic_cloudchem
