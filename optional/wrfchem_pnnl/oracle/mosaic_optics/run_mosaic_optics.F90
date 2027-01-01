! WOOF-OPTIN: wrfchem_pnnl
! optical_averaging (chem/module_optical_averaging.F, WRF v4.8.1) as optical_driver calls it for aer_op_opt 3
! (VOLUME_EXACT), 4 (MAXWELL_EXACT) and 5 (SHELL_EXACT) on chem_opt = 9's MOSAIC sections: WRF's own
! init_data_mosaic_asect, then one 20-level column of run_mosaic_driver's compositions with aerosol water, some
! sections emptied, some pure black carbon and some thinned to a tenth of their mass.
!
!   run_mosaic_optics OUTDIR CASE AER_OP_OPT
program run_mosaic_optics
  use oracle_io
  use module_configure, only: grid_config_rec_type
  use module_state_description, only: num_chem, num_moist, p_qv, p_qc, &
      p_sulf, p_hno3, p_hcl, p_nh3, p_n2o5, p_o3, p_so2, p_ho, cbmz_mosaic_4bin_aq
  use module_data_mosaic_asect
  use module_data_rrtmgaeropt, only: nlwbands
  use module_mosaic_driver, only: init_data_mosaic_asect
  use module_optical_averaging, only: optical_averaging
  implicit none
  integer, parameter :: nk = 20, nsp = 4
  type(grid_config_rec_type) :: config_flags
  logical :: is_aerosol(num_chem)
  integer :: vbs_nbin(1), icase, ibuf(4096), nib, k, l, isize, aer_op_opt, option_method, option_mie
  real :: chem(1, nk, 1, num_chem), moist(1, nk, 1, num_moist), t_phy(1, nk, 1), p_phy(1, nk, 1), rho_phy(1, nk, 1)
  real :: dt, alt(1, nk, 1), dz8w(1, nk, 1), zero3(1, nk, 1)
  real, dimension(1, nk, 1, nsp) :: tauaersw, extaersw, gaersw, waersw, bscoefsw, l2aer, l3aer, l4aer, l5aer, &
      l6aer, l7aer
  real, dimension(1, nk, 1, nlwbands) :: tauaerlw, extaerlw
  character(len=1024) :: root
  character(len=32) :: arg
  call oracle_root(root)
  call get_command_argument(2, arg)
  read(arg, *) icase
  call get_command_argument(3, arg)
  read(arg, *) aer_op_opt
  ! optical_driver.F's aer_op_opt_select
  select case (aer_op_opt)
  case (3)
    option_method = 1; option_mie = 2
  case (4)
    option_method = 2; option_mie = 2
  case (5)
    option_method = 3; option_mie = 2
  case default
    stop 'aer_op_opt 3, 4 or 5'
  end select
  vbs_nbin(1) = 0
  config_flags%chem_opt = cbmz_mosaic_4bin_aq
  config_flags%phot_opt = 3
  config_flags%gaschem_onoff = 1
  config_flags%dust_opt = 0
  call init_data_mosaic_asect(1, config_flags, vbs_nbin, is_aerosol)
  call make_column(icase, dt)
  zero3 = 0.0
  do k = 1, nk
    alt(1, k, 1) = 1.0 / rho_phy(1, k, 1)
    dz8w(1, k, 1) = 150.0 + 25.0 * (k - 1) + 10.0 * mod(icase, 3)
    do isize = 1, nsize_aer(1)
      ! aerosol water: 0 to 3 times the sulfate; every 5th case empties a section per level (every 10th its number
      ! too), every 7th makes one pure black carbon, every 4th thins one to a tenth of its mass
      chem(1, k, 1, waterptr_aer(isize, 1)) = 0.5 * mod(icase + k + isize, 7) * &
          chem(1, k, 1, lptr_so4_aer(isize, 1, 1))
      if (mod(icase, 5) == 0 .and. mod(k, nsize_aer(1)) + 1 == isize) then
        do l = 1, ncomp_aer(1)
          if (massptr_aer(l, isize, 1, ai_phase) >= 2) chem(1, k, 1, massptr_aer(l, isize, 1, ai_phase)) = 0.0
        end do
        chem(1, k, 1, waterptr_aer(isize, 1)) = 0.0
        if (mod(icase, 10) == 0) chem(1, k, 1, numptr_aer(isize, 1, ai_phase)) = 0.0
      end if
      if (mod(icase, 7) == 0 .and. mod(k + 1, nsize_aer(1)) + 1 == isize) then
        do l = 1, ncomp_aer(1)
          if (massptr_aer(l, isize, 1, ai_phase) >= 2 .and. massptr_aer(l, isize, 1, ai_phase) /= &
              lptr_bc_aer(isize, 1, 1)) chem(1, k, 1, massptr_aer(l, isize, 1, ai_phase)) = 0.0
        end do
        chem(1, k, 1, lptr_bc_aer(isize, 1, 1)) = 0.3 / rho_phy(1, k, 1)
        chem(1, k, 1, waterptr_aer(isize, 1)) = 0.0
      end if
      if (mod(icase, 4) == 0 .and. mod(k + 2, nsize_aer(1)) + 1 == isize) then
        do l = 1, ncomp_aer(1)
          if (massptr_aer(l, isize, 1, ai_phase) >= 2) chem(1, k, 1, massptr_aer(l, isize, 1, ai_phase)) = &
              0.1 * chem(1, k, 1, massptr_aer(l, isize, 1, ai_phase))
        end do
        chem(1, k, 1, waterptr_aer(isize, 1)) = 0.1 * chem(1, k, 1, waterptr_aer(isize, 1))
      end if
    end do
  end do
  write(arg, '(i1, i3.3)') aer_op_opt, icase
  call oracle_open(trim(arg))
  nib = 0
  call runtime_values()
  call oracle_put('runtime', ibuf(1:nib))
  call oracle_put('chem_in', chem(1, :, 1, :))
  call oracle_put('alt', alt(1, :, 1))
  call oracle_put('dz8w', dz8w(1, :, 1))
  tauaersw = -7.0; extaersw = -7.0; gaersw = -7.0; waersw = -7.0; bscoefsw = -7.0
  l2aer = -7.0; l3aer = -7.0; l4aer = -7.0; l5aer = -7.0; l6aer = -7.0; l7aer = -7.0
  tauaerlw = -7.0; extaerlw = -7.0
  call optical_averaging(1, 0.0d0, dt, config_flags, nsize_aer(1), .true., option_method, option_mie, chem, &
                         dz8w, alt, zero3, zero3, zero3, tauaersw, extaersw, gaersw, waersw, bscoefsw, &
                         l2aer, l3aer, l4aer, l5aer, l6aer, l7aer, zero3, zero3, zero3, zero3, zero3, zero3, zero3, &
                         zero3, tauaerlw, extaerlw, &
                         1, 2, 1, 2, 1, nk + 1, 1, 1, 1, 1, 1, nk, 1, 1, 1, 1, 1, nk)
  call oracle_put('tauaersw', tauaersw(1, :, 1, :))
  call oracle_put('extaersw', extaersw(1, :, 1, :))
  call oracle_put('gaersw', gaersw(1, :, 1, :))
  call oracle_put('waersw', waersw(1, :, 1, :))
  call oracle_put('bscoefsw', bscoefsw(1, :, 1, :))
  call oracle_put('l2aer', l2aer(1, :, 1, :))
  call oracle_put('l3aer', l3aer(1, :, 1, :))
  call oracle_put('l4aer', l4aer(1, :, 1, :))
  call oracle_put('l5aer', l5aer(1, :, 1, :))
  call oracle_put('l6aer', l6aer(1, :, 1, :))
  call oracle_put('l7aer', l7aer(1, :, 1, :))
  call oracle_put('tauaerlw', tauaerlw(1, :, 1, :))
  call oracle_put('extaerlw', extaerlw(1, :, 1, :))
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

end program run_mosaic_optics
