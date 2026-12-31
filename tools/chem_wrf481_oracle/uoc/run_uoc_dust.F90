! WRF v4.8.1 University of Cologne dust (dust_opt = 4) column oracle.
! Drives the byte-unmodified uoc_dust_driver (chem/module_uoc_dust.F) on a
! 40 x 2 patch: every soil texture 1-12 alone, mixed textures, a dominant
! category with no top-soil fraction (smois_cor carried from the previous
! cell), no texture 1-12 at all (every diagnostic carried), zero, dry, wet
! and > 1 soil moisture, vegetation cover 0-98 % (the 0.95 cap), friction
! velocities under and over threshold, no and tiny erodibility.  Variants:
! dust_schme 1-3 (imod) x sf_surface_physics 2 (Noah DRYSMC, SOILPARM.TBL
! STAS), 3 (RUC DRYSMC, STAS-RUC), 4 (Noah-MP: Noah's table never filled)
! and 1 (the driver's own thr), two consecutive steps each.
program run_uoc_dust
  use uoc_dust
  use module_configure
  use module_state_description
  use module_sf_noahlsm, only: DRYSMC
  use module_sf_ruclsm, only: drysmc_ruc => drysmc
  use oracle_io
  implicit none
  integer, parameter :: nx = 40, ny = 2, nz = 3
  type(grid_config_rec_type) :: cfg
  real :: chem(nx, nz, ny, num_chem), emis(nx, 1, ny, num_emis_dust)
  real :: rho(nx, nz, ny), dz(nx, nz, ny), smois(nx, 4, ny)
  real :: ust(nx, ny), veg(nx, ny), ustt(nx, ny), rough(nx, ny), smc(nx, ny)
  real :: soilc(nx, 16, ny), erod(nx, ny, 3), dt
  integer :: soil(nx, ny), i, j, k, q, a, b, imod, isf, step, sfs(4)
  real :: stas(19), stasruc(19)
  character(len=1024) :: root
  character(len=80) :: name
  ! run/SOILPARM.TBL v4.8.1, DRYSMC column of the STAS and STAS-RUC sets.
  data stas /0.010, 0.028, 0.047, 0.084, 0.061, 0.066, 0.069, 0.120, 0.103, &
             0.100, 0.126, 0.138, 0.066, 0.0, 0.006, 0.028, 0.030, 0.006, 0.01/
  data stasruc /0.002, 0.035, 0.041, 0.034, 0.034, 0.050, 0.068, 0.060, 0.050, &
                0.070, 0.070, 0.068, 0.027, 0.0, 0.004, 0.065, 0.030, 0.006, 0.01/
  call oracle_root(root)
  sfs = (/2, 3, 4, 1/)
  do imod = 1, 3
    do isf = 1, 4
      cfg%sf_surface_physics = sfs(isf)
      DRYSMC = 0.; drysmc_ruc = 0.
      if (sfs(isf) == 2) DRYSMC(1:19) = stas
      if (sfs(isf) == 3) drysmc_ruc(1:19) = stasruc
      chem = 0.; emis = 0.; smois = 0.; soilc = 0.; erod = 0.
      ustt = -1.; rough = -1.; smc = -1.
      do j = 1, ny
        do i = 1, nx
          do k = 1, nz
            rho(i, k, j) = 1.1 + 0.002*i - 0.05*(k - 1) + 0.01*j
            dz(i, k, j) = 20. + 0.5*i + 3.*(k - 1)
            do q = 1, num_chem
              chem(i, k, j, q) = 5. + 2.*q + 0.1*i + 0.3*k + 0.7*j
            end do
          end do
          do q = 1, num_emis_dust
            emis(i, 1, j, q) = 1.e-4*q + 1.e-6*i
          end do
          erod(i, j, :) = (/0.1, 0.2, 0.05/)
          ust(i, j) = 0.15 + 0.09*mod(i, 13) + 0.05*(j - 1)
          veg(i, j) = 15.*mod(i, 4)
          smois(i, 1, j) = 0.02*mod(i, 7) + 0.15*(j - 1)
          smois(i, 2:4, j) = 0.3
          if (i >= 2 .and. i <= 13) then
            soil(i, j) = i - 1
            soilc(i, i - 1, j) = 1.
          else if (i >= 14 .and. i <= 25) then
            a = mod(i, 12) + 1
            b = mod(i + 5, 12) + 1
            soil(i, j) = a
            soilc(i, a, j) = 0.6
            soilc(i, b, j) = 0.3
            soilc(i, 13, j) = 0.1
            if (i == 20) soil(i, j) = 14
            if (i == 21) soil(i, j) = 13
          else if (i == 26) then
            soil(i, j) = 15
            soilc(i, 15, j) = 1.
          else if (i == 27) then
            soil(i, j) = 1
          else
            a = mod(3*i, 12) + 1
            soil(i, j) = a
            soilc(i, a, j) = 1.
          end if
        end do
      end do
      soil(1, :) = 1
      soilc(1, 1, :) = 1.
      erod(1, :, :) = 0.
      veg(30, :) = 98.
      veg(31, :) = 0.
      smois(32, 1, :) = 1.2
      smois(33, 1, :) = 0.
      erod(34, :, 1:2) = 0.
      erod(34, :, 3) = 1.e-6
      erod(35, :, :) = 0.
      ust(36, :) = 2.5
      ust(37, :) = 0.
      dt = 60.
      if (imod == 2) dt = 120.
      do step = 1, 2
        write(name, '("schme_",I1,"_sf_",I1,"_step_",I1)') imod, sfs(isf), step
        call oracle_open(trim(name))
        call oracle_put('imod', imod)
        call oracle_put('sf_surface_physics', cfg%sf_surface_physics)
        call oracle_put('drysmc_noah_before', DRYSMC(1:12))
        call oracle_put('drysmc_ruc', drysmc_ruc(1:12))
        call oracle_put('dt', dt)
        call oracle_put('g', 9.81)
        call oracle_put('chem_before', chem)
        call oracle_put('edust_before', emis)
        call oracle_put('rho_phy', rho)
        call oracle_put('dz8w', dz)
        call oracle_put('smois_before', smois)
        call oracle_put('ust', ust)
        call oracle_put('isltyp', soil)
        call oracle_put('vegfra', veg)
        call oracle_put('soil_top_cat', soilc)
        call oracle_put('erod', erod)
        call oracle_put('ust_t_before', ustt)
        call oracle_put('rough_cor_before', rough)
        call oracle_put('smois_cor_before', smc)
        call uoc_dust_driver(dt, cfg, chem, rho, dz, smois, ust, soil, veg, 9.81, &
          emis, ustt, imod, rough, smc, soilc, erod,                           &
          1, nx, 1, ny, 1, nz, 1, nx, 1, ny, 1, nz, 1, nx, 1, ny, 1, nz)
        call oracle_put('drysmc_used', DRYSMC(1:12))
        call oracle_put('chem_after', chem)
        call oracle_put('edust_after', emis)
        call oracle_put('smois_after', smois)
        call oracle_put('ust_t_after', ustt)
        call oracle_put('rough_cor_after', rough)
        call oracle_put('smois_cor_after', smc)
        call oracle_close()
      end do
    end do
  end do
end program run_uoc_dust
