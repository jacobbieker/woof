! WRF v4.8.1 GOCART DMS ocean emission (dmsemis_opt = 1) column oracle.
! Drives the byte-unmodified gocart_dmsemis / srcdms
! (chem/module_gocart_dmsemis.F) on a 40 x 2 patch: land and water cells,
! seawater DMS 0-20 nM, 10 m winds under 3.6, 3.6-13 and over 13 m/s (and the
! band edges), skin temperatures -2 to 32 C, a lowest layer under 12 m (WRF
! switches to the layer wind), three time steps including a fractional one
! (ifix truncates), two grid spacings, two consecutive steps each.
program run_dms
  use module_dms_emis
  use module_configure
  use module_state_description
  use oracle_io
  implicit none
  integer, parameter :: nx = 40, ny = 2, nz = 3
  type(grid_config_rec_type) :: cfg
  real :: chem(nx, nz, ny, num_chem), alt(nx, nz, ny), t(nx, nz, ny)
  real :: u(nx, nz, ny), v(nx, nz, ny), rho(nx, nz, ny), dz(nx, nz, ny)
  real :: p8w(nx, nz, ny), u10(nx, ny), v10(nx, ny), dms0(nx, ny), tsk(nx, ny)
  real :: xland(nx, ny), dt, dx
  integer :: ivg(nx, ny), isl(nx, ny), i, j, k, q, variant, step
  character(len=1024) :: root
  character(len=80) :: name
  real :: dts(3), dxs(3)
  call oracle_root(root)
  dts = (/60., 90.5, 600./)
  dxs = (/12000., 3000., 27000./)
  do variant = 1, 3
    dt = dts(variant)
    dx = dxs(variant)
    do j = 1, ny
      do i = 1, nx
        do k = 1, nz
          do q = 1, num_chem
            chem(i, k, j, q) = 1.e-4*q + 2.e-6*i + 1.e-5*k + 3.e-6*j
          end do
          alt(i, k, j) = 0.82 + 0.01*k
          t(i, k, j) = 285. + 0.3*i - 6.*(k - 1)
          u(i, k, j) = 0.4*i - 3. + 0.5*k
          v(i, k, j) = 1.5 - 0.1*i + 0.2*j
          rho(i, k, j) = 1.2 - 0.05*(k - 1)
          dz(i, k, j) = 25. + 2.*k
          p8w(i, k, j) = 101300. - 290.*(k - 1) - 10.*i - 50.*j
        end do
        u10(i, j) = 0.36*(i - 1) + 0.1*j
        v10(i, j) = 0.2*mod(i, 5) - 0.3*(j - 1)
        dms0(i, j) = 0.5*mod(i, 9) + 0.25*j + 0.1*variant
        tsk(i, j) = 271.15 + 0.85*i + 0.5*j
        xland(i, j) = 2.
        ivg(i, j) = 17
        isl(i, j) = 14
      end do
    end do
    xland(1:3, :) = 1.
    ivg(1:3, :) = 7
    isl(1:3, :) = 3
    dms0(4, :) = 0.
    dms0(5, :) = 20.
    dz(6, :, :) = 8.
    dz(7, 1, :) = 11.99
    u10(8, :) = 3.6
    v10(8, :) = 0.
    u10(9, :) = 13.
    v10(9, :) = 0.
    u10(10, :) = 0.
    v10(10, :) = 0.
    do step = 1, 2
      write(name, '("variant_",I1,"_step_",I1)') variant, step
      call oracle_open(trim(name))
      call oracle_put('dt', dt)
      call oracle_put('dx', dx)
      call oracle_put('g', 9.81)
      call oracle_put('chem_before', chem)
      call oracle_put('alt', alt)
      call oracle_put('t_phy', t)
      call oracle_put('u_phy', u)
      call oracle_put('v_phy', v)
      call oracle_put('rho_phy', rho)
      call oracle_put('dz8w', dz)
      call oracle_put('p8w', p8w)
      call oracle_put('u10', u10)
      call oracle_put('v10', v10)
      call oracle_put('dms_0', dms0)
      call oracle_put('tsk', tsk)
      call oracle_put('xland', xland)
      call oracle_put('ivgtyp', ivg)
      call oracle_put('isltyp', isl)
      call gocart_dmsemis(dt, cfg, alt, t, u, v, chem, rho, dz, u10, v10, p8w, &
        dms0, tsk, ivg, isl, xland, dx, 9.81,                                &
        1, nx, 1, ny, 1, nz, 1, nx, 1, ny, 1, nz, 1, nx, 1, ny, 1, nz)
      call oracle_put('chem_after', chem)
      call oracle_close()
    end do
  end do
end program run_dms
