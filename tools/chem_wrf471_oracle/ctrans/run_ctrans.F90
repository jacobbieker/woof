! WRF-Chem's subgrid convective transport of the chem species (chem_conv_tr
! = 1, chem/module_ctrans_grell.F grelldrvct) on 32 columns of 36 levels,
! called as chem_driver calls it (chem/chem_driver.F:1149-1172, WRF 4.8.1):
!
!   grelldrvct(grid%DT, ktau, grid%DX, rho, grid%RAINCV_B, chem, U_phy,
!              V_phy, t_phy, moist, dz8w, p_phy, XLV, CP, G, r_v, z_at_w,
!              cu_co_ten, wd_*, volc_diags, wd_*, k22_shallow, kbcon_shallow,
!              ktop_shallow, xmb_shallow, ishallow, num_moist, numgas,
!              num_chem, chem_opt, 0, conv_tr_wetscav, conv_tr_aqchem,
!              ids..kde, ims..kme, its, ite, jts, jte, kts, k_end)
!
! with k_end = kpe = kde (the patch's staggered top) and numgas =
! get_last_gas(chem_opt) (share/module_chem_share.F).  ishallow = 0 and
! conv_tr_aqchem = 0.  One build per package (stub_ctrans.F90, -DPKG_*);
! each build writes one case: the inputs, then chem after the call with
! conv_tr_wetscav = 0 (chem_ws0) and with conv_tr_wetscav = 1 (chem_ws1),
! each from the same inputs.
!
! Columns are conditionally unstable soundings (295-308 K at the ground,
! 6.5 K/km to a 14 km tropopause, moist below 3 km) under a convective rain
! rate drawn per column; every eighth column is dry (no cloud can form, so
! the call must leave it alone), and every fifth has no rain (pret = 0).
! Species start log-uniform over four decades, decreasing with height, and
! about 5% of the values are exactly 0 (the epsilc floor).  All inputs come
! from a deterministic integer generator and are written.
program run_ctrans
  use oracle_io
  use module_state_description
  use module_model_constants, only: xlv, cp, g, r_v, r_d
  use module_ctrans_grell, only: grelldrvct
  implicit none
  integer, parameter :: nx = 32, nz = 36, nk = nz + 1
  real, parameter :: dt = 60., dx = 27000.
  real :: chem(nx, nk, 1, num_chem), chem0(nx, nk, 1, num_chem)
  real :: moist(nx, nk, 1, num_moist)
  real, dimension(nx, nk, 1) :: t_phy, p_phy, u_phy, v_phy, rho, dz8w, z_at_w, cu_co_ten
  real, dimension(nx, 1) :: raincv, xmb_shallow, wd_no3, wd_so4, wd_nh4, wd_oa, &
       wd_so2, wd_sulf, wd_hno3, wd_nh3, wd_cvasoa, wd_cvbsoa, wd_asoa, wd_bsoa
  real :: volc_diags(nx, 1, num_volc_diags)
  integer, dimension(nx, 1) :: k22_shallow, kbcon_shallow, ktop_shallow
  integer :: i, k, n, ws, numgas
  integer(8) :: seed
  real :: tsfc, psfc, ter, z, zt, tk, rh, es, qs, pw, pw1, tv, dz, wsh, scale
  logical :: dry
  character(len=1024) :: root

  call oracle_root(root)
  seed = 20261223_8 + int(pkg_chem_opt, 8)
#if defined(PKG_RADM2) || defined(PKG_RADM2SORG)
  numgas = p_ho2
#elif defined(PKG_GOCART_SIMPLE)
  numgas = p_msa
#else
  numgas = 0
#endif
  moist = 0.; chem = 0.; t_phy = 0.; p_phy = 0.; u_phy = 0.; v_phy = 0.
  rho = 0.; dz8w = 0.; z_at_w = 0.
  do i = 1, nx
    dry = mod(i, 8) == 0
    tsfc = 295. + 13. * draw()
    psfc = 99000. + 2500. * draw()
    ter = 400. * draw()
    wsh = 1.5e-3 * (draw() - .3)
    z_at_w(i, 1, 1) = ter
    pw = psfc
    do k = 1, nz
      dz = 60. + 22. * real(k - 1) + 10. * draw()
      dz8w(i, k, 1) = dz
      z_at_w(i, k + 1, 1) = z_at_w(i, k, 1) + dz
      z = z_at_w(i, k, 1) + .5 * dz - ter
      zt = min(z, 14000.)
      tk = tsfc - .0065 * zt + .4 * (draw() - .5)
      if (dry) then
        rh = .15
      else if (z < 3000.) then
        rh = .93 - .08 * draw() - .1 * z / 3000.
      else
        rh = max(.15, .75 - .55 * (z - 3000.) / 7000.)
      end if
      es = 611.2 * exp(17.67 * (tk - 273.15) / (tk - 29.65))
      tv = tk * (1. + .61 * .01)
      pw1 = pw * exp(-g * dz / (r_d * tv))
      p_phy(i, k, 1) = sqrt(pw * pw1)
      qs = .622 * es / (p_phy(i, k, 1) - es)
      moist(i, k, 1, p_qv) = max(1.e-7, rh * qs)
      t_phy(i, k, 1) = tk
      rho(i, k, 1) = p_phy(i, k, 1) / (r_d * tk * (1. + .608 * moist(i, k, 1, p_qv)))
      u_phy(i, k, 1) = 12. * (draw() - .5) + wsh * z
      v_phy(i, k, 1) = 12. * (draw() - .5) - .5 * wsh * z
      pw = pw1
      do n = param_first_scalar, num_chem
        scale = 10. ** (-4. + 4. * draw())
        chem(i, k, 1, n) = scale * exp(-z / (2500. + 6000. * draw()))
        if (draw() < .05) chem(i, k, 1, n) = 0.
      end do
    end do
    raincv(i, 1) = 2.5 * draw()
    if (mod(i, 5) == 0) raincv(i, 1) = 0.
  end do
  chem0 = chem

  call oracle_open('case')
  call oracle_put('dt', dt); call oracle_put('numgas', numgas)
  call oracle_put('t_phy', t_phy); call oracle_put('p_phy', p_phy)
  call oracle_put('qv', moist(:, :, :, p_qv))
  call oracle_put('u_phy', u_phy); call oracle_put('v_phy', v_phy)
  call oracle_put('z_at_w', z_at_w); call oracle_put('raincv', raincv)
  call oracle_put('chem_in', chem0)
  do ws = 0, 1
    chem = chem0
    cu_co_ten = 0.; xmb_shallow = 0.; volc_diags = 0.
    k22_shallow = 0; kbcon_shallow = 0; ktop_shallow = 0
    wd_no3 = 0.; wd_so4 = 0.; wd_nh4 = 0.; wd_oa = 0.; wd_so2 = 0.; wd_sulf = 0.
    wd_hno3 = 0.; wd_nh3 = 0.; wd_cvasoa = 0.; wd_cvbsoa = 0.; wd_asoa = 0.; wd_bsoa = 0.
    call grelldrvct(dt, 3, dx, rho, raincv, chem, u_phy, v_phy, t_phy, moist,   &
         dz8w, p_phy, xlv, cp, g, r_v, z_at_w, cu_co_ten,                     &
         wd_no3, wd_so4, wd_nh4, wd_oa, volc_diags,                           &
         wd_so2, wd_sulf, wd_hno3, wd_nh3,                                    &
         wd_cvasoa, wd_cvbsoa, wd_asoa, wd_bsoa,                              &
         k22_shallow, kbcon_shallow, ktop_shallow, xmb_shallow,               &
         0, num_moist, numgas, num_chem, pkg_chem_opt, 0, ws, 0,              &
         1, nx + 1, 1, 2, 1, nk,                                               &
         1, nx, 1, 1, 1, nk,                                                   &
         1, nx, 1, 1, 1, nk)
    if (ws == 0) then
      call oracle_put('chem_ws0', chem)
    else
      call oracle_put('chem_ws1', chem)
    end if
  end do
  call oracle_close()

contains

  ! A 64-bit linear congruential generator (Knuth's MMIX constants), top 24
  ! bits as a real in [0, 1): deterministic on every compiler.
  real function draw()
    seed = seed * 6364136223846793005_8 + 1442695040888963407_8
    draw = real(ishft(seed, -40)) / 16777216.
  end function draw
end program run_ctrans
