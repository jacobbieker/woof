! WRF-Chem's simple Guenther biogenic emissions (bio_emiss_opt = 1) for
! RADM2/RADM2SORG on 25 x 8 columns of 2 levels, in emissions_driver's order
! (chem/emissions_driver.F): bio_emissions (:901-911,
! chem/module_bioemi_simple.F) fills e_bio, then add_biogenics (:1129,
! chem/module_emissions_anthropogenics.F) adds it to the lowest level.  Here
! it is called twice with the same e_bio, as two steps between stepbioe
! steps would.
!
! Column i has USGS class i (1..25, every class of the tables), so every
! branch of biogen and biosplit runs.  The 8 rows of j draw the lowest
! level's temperature (235-320 K), pressure (550-1035 hPa), shortwave
! (0-1100 W m-2, a quarter of them night) and layer depth (15-90 m) from a
! deterministic integer generator.  Five cases cover summer (julday 180), the
! first and last summer days (90 and 270: bio_emissions tests < 90 and
! > 270), and winter (30 and 271), each with its own step.  Every input and
! output is written.
program run_bioemi
  use oracle_io
  use module_state_description
  use module_configure
  use module_bioemi_simple, only: bio_emissions
  use module_emissions_anthropogenics, only: add_biogenics
  implicit none
  integer, parameter :: nx = 25, ny = 8, nz = 2, ncase = 5, ne_area = 41
  integer, parameter :: juldays(ncase) = (/ 180, 30, 90, 270, 271 /)
  real, parameter :: dts(ncase) = (/ 60., 20., 150., 7.5, 33.3 /)
  real :: chem(nx, nz, ny, num_chem), moist(nx, nz, ny, num_moist)
  real, dimension(nx, nz, ny) :: t_phy, p_phy, p8w, t8w, rho_phy, dz8w, z_at_w
  real :: e_bio(nx, ny, ne_area)
  real, dimension(nx, ny) :: gsw, vegfra, rmol, ust, znt, xlat, xlong, zero2
  integer :: ivgtyp(nx, ny)
  integer :: i, j, k, n, c
  integer(8) :: seed
  type(grid_config_rec_type) :: config_flags
  character(len=1024) :: root
  character(len=32) :: name

  call oracle_root(root)
  seed = 20261223_8
  zero2 = 0.
  do c = 1, ncase
    do j = 1, ny
      do i = 1, nx
        ivgtyp(i, j) = i
        gsw(i, j) = 1100. * draw()
        if (draw() < .25) gsw(i, j) = 0.
        vegfra(i, j) = 100. * draw()
        rmol(i, j) = .02 * draw() - .01
        ust(i, j) = .05 + .6 * draw()
        znt(i, j) = .001 + .5 * draw()
        xlat(i, j) = 60. * draw(); xlong(i, j) = 360. * draw() - 180.
        do k = 1, nz
          t_phy(i, k, j) = 235. + 85. * draw() - 6. * real(k - 1)
          p_phy(i, k, j) = (55000. + 48500. * draw()) * (1. - .05 * real(k - 1))
          p8w(i, k, j) = p_phy(i, k, j) * 1.01
          t8w(i, k, j) = t_phy(i, k, j) + .3
          rho_phy(i, k, j) = p_phy(i, k, j) / (287.04 * t_phy(i, k, j))
          dz8w(i, k, j) = 15. + 75. * draw()
          z_at_w(i, k, j) = 0.
          moist(i, k, j, 1) = 0.
          moist(i, k, j, p_qv) = .02 * draw()
          moist(i, k, j, p_qc) = 1.e-4 * draw()
          moist(i, k, j, p_qr) = 0.
          if (draw() < .3) moist(i, k, j, p_qr) = 1.e-4 * draw()
          chem(i, k, j, 1) = 0.
          do n = param_first_scalar, num_chem
            chem(i, k, j, n) = 1.e-3 * draw()
          end do
        end do
        do k = 2, nz
          z_at_w(i, k, j) = z_at_w(i, k - 1, j) + dz8w(i, k - 1, j)
        end do
      end do
    end do
    e_bio = 0.
    write(name, '(A,I0)') 'case', c
    call oracle_open(trim(name))
    call oracle_put('julday', juldays(c)); call oracle_put('dtstep', dts(c))
    call oracle_put('ivgtyp', ivgtyp); call oracle_put('t_phy', t_phy)
    call oracle_put('p_phy', p_phy); call oracle_put('gsw', gsw)
    call oracle_put('dz8w', dz8w); call oracle_put('chem_in', chem)
    call bio_emissions(1, 1, dts(c), 3000., config_flags,                     &
         0., juldays(c), t_phy, moist, p8w, t8w,                                &
         e_bio, p_phy, chem, rho_phy, dz8w, ne_area,                            &
         ivgtyp, gsw, vegfra, rmol, ust, znt, xlat, xlong, z_at_w,              &
         1, nx + 1, 1, ny + 1, 1, nz + 1, 1, nx, 1, ny, 1, nz, 1, nx, 1, ny, 1, nz)
    call oracle_put('e_bio', e_bio)
    call add_biogenics(1, dts(c), dz8w, config_flags, rho_phy, chem,           &
         e_bio, ne_area,                                                        &
         zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2,         &
         zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2,         &
         1, nx + 1, 1, ny + 1, 1, nz + 1, 1, nx, 1, ny, 1, nz, 1, nx, 1, ny, 1, nz)
    call oracle_put('chem_step1', chem)
    call add_biogenics(1, dts(c), dz8w, config_flags, rho_phy, chem,           &
         e_bio, ne_area,                                                        &
         zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2,         &
         zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2,         &
         1, nx + 1, 1, ny + 1, 1, nz + 1, 1, nx, 1, ny, 1, nz, 1, nx, 1, ny, 1, nz)
    call oracle_put('chem_step2', chem)
    call oracle_close()
  end do

contains

  ! A 64-bit linear congruential generator (Knuth's MMIX constants), top 24
  ! bits as a real in [0, 1): deterministic on every compiler.
  real function draw()
    seed = seed * 6364136223846793005_8 + 1442695040888963407_8
    draw = real(ishft(seed, -40)) / 16777216.
  end function draw
end program run_bioemi
