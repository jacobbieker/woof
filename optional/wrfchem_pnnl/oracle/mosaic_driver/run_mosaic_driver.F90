! WOOF-OPTIN: wrfchem_pnnl
! MOSAIC v1's WRF driver layer (WRF v4.8.1) for chem_opt = 7 (CBMZ_MOSAIC_4BIN) with emiss_opt = 4
! (ECBMZ_MOSAIC): WRF's own init_data_mosaic_asect, then on one (i, j) column one of
!   a  mosaic_aerchem_driver (mapaer_tofrom_host, aerchemistry, newnuc, coag, mapaer_tofrom_host),
!   d  mosaic_drydep_driver (the aerosol dry deposition velocities),
!   e  mosaic_addemiss (anthropogenic aerosol emissions and sea salt),
! each in a fresh process after the set-up, as the kernels start each column from the set-up's module state.  The
! driver routines are extracted byte for byte from chem/module_mosaic_driver.F by build.sh; drydep, addemiss and
! the rest compile whole.
!
!   run_mosaic_driver OUTDIR CASE MODE
!
! Writes OUTDIR/<mode>NNN/ (oracle_io): runtime (runtime_values.inc: the Registry indices and counts and the
! namelist keys, in the kernel's order), the inputs, and the outputs.
program run_mosaic_driver
  use oracle_io
  use module_configure, only: grid_config_rec_type
  use module_state_description, only: num_chem, num_moist, num_emis_ant, num_ebu, num_emis_dust, p_qv, p_qc, &
      p_sulf, p_hno3, p_hcl, p_nh3, p_n2o5, p_o3, p_so2, p_ho, cbmz_mosaic_4bin, ecbmz_mosaic
  use module_data_mosaic_asect
  use module_data_mosaic_other, only: ktemp
  use module_mosaic_driver, only: init_data_mosaic_asect, mosaic_aerchem_driver
  use module_mosaic_drydep, only: mosaic_drydep_driver
  use module_mosaic_addemiss, only: mosaic_addemiss
  implicit none
  integer, parameter :: nk = 20, kemit = 9, nsoil = 5
  type(grid_config_rec_type) :: config_flags
  logical :: is_aerosol(num_chem)
  integer :: vbs_nbin(1), icase, ibuf(4096), nib, k, l, ivgtyp(1, 1), isltyp(1, 1)
  real :: chem(1, nk, 1, num_chem), moist(1, nk, 1, num_moist), t_phy(1, nk, 1), p_phy(1, nk, 1), rho_phy(1, nk, 1)
  real :: ph(1, nk, 1, 4), ust(1, 1), aer_res(1, 1), ddvel(1, 1, num_chem), dt
  real :: u10(1, 1), v10(1, 1), xland(1, 1), slai(1, 1), alt(1, nk, 1), dz8w(1, nk, 1), smois(1, nsoil, 1)
  real :: emis_ant(1, kemit, 1, num_emis_ant), ebu(1, nk, 1, num_ebu), u_phy(1, nk, 1), v_phy(1, nk, 1)
  real :: erod(1, 1, 3), seas_flux(1, 1), emis_dust(1, 1, 1, num_emis_dust), g, dx
  real(kind=8) :: curr_secs
  character(len=1024) :: root
  character(len=32) :: arg
  character(len=1) :: mode
  integer :: seasalt, ktau
  integer, parameter :: seasalt_cases(4) = (/ 0, 1, 3, 4 /)

  call oracle_root(root)
  call get_command_argument(2, arg)
  read(arg, *) icase
  call get_command_argument(3, mode)
  vbs_nbin(1) = 0
  config_flags%chem_opt = cbmz_mosaic_4bin
  config_flags%emiss_opt = ecbmz_mosaic
  config_flags%n2o5_hetchem = mod(icase - 1, 3)
  config_flags%kemit = kemit
  config_flags%num_soil_layers = nsoil
  config_flags%start_month = 7
  call init_data_mosaic_asect(1, config_flags, vbs_nbin, is_aerosol)
  call make_column(icase, dt)
  write(arg, '(a, i3.3)') mode, icase
  call oracle_open(trim(arg))
  nib = 0
  call runtime_values()
  call oracle_put('runtime', ibuf(1:nib))
  call oracle_put('chem_in', chem(1, :, 1, :))
  curr_secs = 3600.d0 * icase
  ktau = 4 + icase
  select case (mode)
  case ('a')
    call oracle_put('moist', moist(1, :, 1, :))
    call oracle_put('tpr', reshape((/ t_phy(1, :, 1), p_phy(1, :, 1), rho_phy(1, :, 1) /), (/ nk, 3 /)))
    call oracle_put('dt', dt)
    ph = -7.0
    call mosaic_aerchem_driver(1, curr_secs, ktau, dt, ktau, dt, config_flags, t_phy, rho_phy, p_phy, moist, &
                               chem, vbs_nbin, ph(:, :, :, 1), ph(:, :, :, 2), ph(:, :, :, 3), ph(:, :, :, 4), &
                               1, 2, 1, 2, 1, nk + 1, 1, 1, 1, 1, 1, nk, 1, 1, 1, 1, 1, nk)
    call oracle_put('chem_out', chem(1, :, 1, :))
  case ('d')
    call oracle_put('moist', moist(1, :, 1, :))
    call oracle_put('tpr', reshape((/ t_phy(1, :, 1), p_phy(1, :, 1), rho_phy(1, :, 1) /), (/ nk, 3 /)))
    ust = 0.05 + 0.02 * mod(icase, 17)
    aer_res = 20.0 + 15.0 * mod(icase, 7)
    call oracle_put('ust_res', (/ ust(1, 1), aer_res(1, 1) /))
    ddvel = -7.0
    call mosaic_drydep_driver(1, curr_secs, ktau, dt, config_flags, 12.0, 180, t_phy, rho_phy, p_phy, ust, &
                              aer_res, moist, chem, ddvel, &
                              1, 2, 1, 2, 1, nk + 1, 1, 1, 1, 1, 1, nk, 1, 1, 1, 1, 1, nk)
    call oracle_put('ddvel', ddvel(1, 1, :))
    call oracle_put('chem_out', chem(1, :, 1, :))
  case ('e')
    seasalt = mod(icase - 1, 4)
    if (seasalt >= 2) seasalt = seasalt + 1
    u10 = 2.0 + 1.5 * mod(icase, 9); v10 = -1.0 + 0.7 * mod(icase, 5)
    xland = 2.0; if (mod(icase, 3) == 0) xland = 1.0
    slai = 0.0; g = 9.81; dx = 12000.0
    do k = 1, nk
      alt(1, k, 1) = 1.0 / rho_phy(1, k, 1)
      dz8w(1, k, 1) = 50.0 + 25.0 * (k - 1)
      u_phy(1, k, 1) = u10(1, 1) * (1.0 + 0.1 * k); v_phy(1, k, 1) = v10(1, 1)
    end do
    smois = 0.2; ivgtyp = 16; isltyp = 14; erod = 0.0; ebu = 0.0; emis_dust = 0.0
    do l = 1, num_emis_ant
      do k = 1, kemit
        emis_ant(1, k, 1, l) = 0.01 * mod(l * 7 + k * 3 + icase, 13) / k
      end do
    end do
    call oracle_put('emis_ant', emis_ant(1, :, 1, :))
    call oracle_put('col', (/ u10(1, 1), v10(1, 1), xland(1, 1), slai(1, 1), 0.3, g, alt(1, :, 1), dz8w(1, :, 1), &
                               u_phy(1, :, 1), v_phy(1, :, 1), rho_phy(1, :, 1), rho_phy(1, :, 1) * 0.0 /))
    call oracle_put('ipar', (/ ktau, 0, 0, 0, seasalt, kemit, ivgtyp(1, 1), isltyp(1, 1) /))
    call oracle_put('fpar', (/ dt, dx /))
    ust = 0.3
    seas_flux = -7.0
    call mosaic_addemiss(1, dt, u10, v10, alt, dz8w, xland, config_flags, chem, slai, ust, smois, ivgtyp, isltyp, &
                         emis_ant, ebu, 0, 0, ktau, u_phy, v_phy, rho_phy, g, dx, erod, 0, seasalt, seas_flux, &
                         emis_dust, 1, 2, 1, 2, 1, nk + 1, 1, 1, 1, 1, 1, nk, 1, 1, 1, 1, 1, nk)
    call oracle_put('seas_flux', seas_flux(1, 1))
    call oracle_put('chem_out', chem(1, :, 1, :))
  end select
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

end program run_mosaic_driver
