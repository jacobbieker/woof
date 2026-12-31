! WRF-Chem's BEIS 3.1.4 biogenic emissions (bio_emiss_opt = 2, BEIS314) for
! RADM2SORG on 24 x 10 columns of 2 levels, in emissions_driver's order
! (chem/emissions_driver.F:912-938): bio_emissions_beis314
! (chem/module_bioemi_beis314.F) fills the ebio_* fluxes (mol km-2 hr-1),
! then add_biogenics (chem/module_emissions_anthropogenics.F:274-446, case
! BEIS314) adds them to the lowest level.  Here add_biogenics runs twice on
! the same fluxes, as two steps between stepbioe steps would.
!
! Eight cases vary julday (chem_driver's 0-based ijulian; growseason stops
! WRF at 0, so the cases take 1, 90, 91, 120, 200, 304, 305, 365: both
! edges of the growing season 91..304), gmt, curr_secs (real(8),
! fractional) and dtstep.  Each column draws the lowest level's t_phy
! (190-330 K: below the 200 K message, above the 315 K clamp, both sides of
! hrno's 268.869 K and 303 K), p_phy, rho_phy and dz8w, gsw (0-1100 W m-2, a
! quarter of them 0), xlat (-70..70), xlong (-180..180), slai (0-8, an
! eighth of them at or below 0.1), the 17 sebio_* reference emissions
! (0-1000) and the three NO inputs (0-50).
!
! Written per case: every input; every ebio_* flux; calc_zenithb's zenith,
! its cosine and getpar's pardb/pardif per column (calling the module
! procedures directly with WRF's own gmtp, for review only); the lowest level
! of the ROWS rows add_biogenics' BEIS314 case touches for radm2sorg, as
! (nx, ny, nrows), before and after each add; and two flags, each 1 when it
! holds word for word: upper_unchanged (level 2 of every chem row equals
! chem_in after both adds) and rest_unchanged (the lowest level of every row
! not in ROWS equals chem_in after both adds).
program run_beis
  use oracle_io
  use module_state_description
  use module_configure
  use module_bioemi_beis314, only: bio_emissions_beis314, calc_zenithb, getpar
  use module_emissions_anthropogenics, only: add_biogenics
  implicit none
  integer, parameter :: nx = 24, ny = 10, nz = 2, ncase = 8
  integer, parameter :: ne_area = num_chem, nrows = 13, nse = 17, nout = 18
  integer, parameter :: juldays(ncase) = (/ 1, 90, 91, 120, 200, 304, 305, 365 /)
  real, parameter :: gmts(ncase) = (/ 0., 6.5, 12., 18., 23.75, 3., 15.25, 21. /)
  real, parameter :: dts(ncase) = (/ 60., 30., 90., 120., 45., 20., 75., 150. /)
  real(8), parameter :: secs(ncase) = (/ 0._8, 3725.25_8, 43199.5_8, 1800.125_8,  &
                                         7200.75_8, 86399.5_8, 100.5_8, 50000.25_8 /)
  integer, parameter :: rows(nrows) = (/ p_iso, p_oli, p_xyl, p_hc3, p_olt,  &
       p_ket, p_ald, p_hcho, p_eth, p_ora2, p_co, p_no, p_ol2 /)
  character(len=4), parameter :: se_names(nse) = (/ 'iso ', 'oli ', 'api ',  &
       'lim ', 'xyl ', 'hc3 ', 'ete ', 'olt ', 'ket ', 'ald ', 'hcho', 'eth ',  &
       'ora2', 'co  ', 'nr  ', 'sesq', 'mbo ' /)
  ! ebio_* in the subroutine's argument order
  character(len=4), parameter :: out_names(nout) = (/ 'iso ', 'oli ', 'api ',  &
       'lim ', 'xyl ', 'hc3 ', 'ete ', 'olt ', 'ket ', 'ald ', 'hcho', 'eth ',  &
       'ora2', 'co  ', 'nr  ', 'no  ', 'sesq', 'mbo ' /)
  real :: chem(nx, nz, ny, num_chem), chem_in(nx, nz, ny, num_chem)
  real, dimension(nx, nz, ny) :: t_phy, p_phy, rho_phy, dz8w
  real :: se(nx, ny, nse), eb(nx, ny, nout), sel(nx, ny, nrows)
  real, dimension(nx, ny) :: gsw, xlat, xlong, slai, noag_grow, noag_nongrow,  &
       nononag, zen, coszen, pardb, pardif
  real :: e_bio(nx, ny, ne_area)
  real :: gmtp
  integer :: i, j, k, n, c, iflag
  integer(8) :: seed
  logical :: in_rows(num_chem)
  type(grid_config_rec_type) :: config_flags
  character(len=1024) :: root
  character(len=32) :: name

  call oracle_root(root)
  config_flags%chem_opt = radm2sorg
  config_flags%bio_emiss_opt = beis314
  seed = 20261227_8
  e_bio = 0.
  in_rows = .false.
  in_rows(rows) = .true.
  do c = 1, ncase
    do j = 1, ny
      do i = 1, nx
        gsw(i, j) = 1100. * draw()
        if (draw() < .25) gsw(i, j) = 0.
        xlat(i, j) = 140. * draw() - 70.
        xlong(i, j) = 360. * draw() - 180.
        slai(i, j) = 8. * draw()
        if (draw() < .125) slai(i, j) = .1 * draw()
        do n = 1, nse
          se(i, j, n) = 1000. * draw()
        end do
        noag_grow(i, j) = 50. * draw()
        noag_nongrow(i, j) = 50. * draw()
        nononag(i, j) = 50. * draw()
        do k = 1, nz
          t_phy(i, k, j) = 190. + 140. * draw() - 6. * real(k - 1)
          p_phy(i, k, j) = (55000. + 48500. * draw()) * (1. - .05 * real(k - 1))
          rho_phy(i, k, j) = p_phy(i, k, j) / (287.04 * t_phy(i, k, j))
          dz8w(i, k, j) = 15. + 75. * draw()
          chem(i, k, j, 1) = 0.
          do n = param_first_scalar, num_chem
            chem(i, k, j, n) = 1.e-3 * draw()
          end do
        end do
      end do
    end do
    chem_in = chem
    eb = -1.
    write(name, '(A,I0)') 'case', c
    call oracle_open(trim(name))
    call oracle_put('julday', juldays(c)); call oracle_put('gmt', gmts(c))
    call oracle_put('curr_secs', secs(c)); call oracle_put('dtstep', dts(c))
    call oracle_put('t_phy', t_phy(:, 1, :)); call oracle_put('p_phy', p_phy(:, 1, :))
    call oracle_put('rho_phy', rho_phy(:, 1, :)); call oracle_put('dz8w', dz8w(:, 1, :))
    call oracle_put('gsw', gsw); call oracle_put('xlat', xlat)
    call oracle_put('xlong', xlong); call oracle_put('slai', slai)
    do n = 1, nse
      call oracle_put('sebio_' // trim(se_names(n)), se(:, :, n))
    end do
    call oracle_put('noag_grow', noag_grow); call oracle_put('noag_nongrow', noag_nongrow)
    call oracle_put('nononag', nononag)
    call oracle_put('rows', rows)
    call pick(chem_in); call oracle_put('chem_in', sel)
    ! bio_emissions_beis314's own clock and geometry (its :151-152, :216-224),
    ! the same statements on the same kinds, for review.
    gmtp = curr_secs_hours(secs(c))
    gmtp = mod(gmts(c) + gmtp, 24.)
    call oracle_put('gmtp', gmtp)
    do j = 1, ny
      do i = 1, nx
        call calc_zenithb(xlat(i, j), -xlong(i, j), juldays(c), gmtp, zen(i, j))
        coszen(i, j) = cos(zen(i, j))
        call getpar(gsw(i, j), .01 * p_phy(i, 1, j), zen(i, j), pardb(i, j), pardif(i, j))
      end do
    end do
    call oracle_put('zen', zen); call oracle_put('coszen', coszen)
    call oracle_put('pardb', pardb); call oracle_put('pardif', pardif)
    call bio_emissions_beis314(1, config_flags, 1, secs(c),                   &
         dts(c), juldays(c), gmts(c), xlat, xlong, t_phy, p_phy, gsw,          &
         se(:,:,1), se(:,:,2), se(:,:,3), se(:,:,4), se(:,:,5),                &
         se(:,:,6), se(:,:,7), se(:,:,8), se(:,:,9), se(:,:,10),               &
         se(:,:,11), se(:,:,12), se(:,:,13), se(:,:,14), se(:,:,15),           &
         se(:,:,16), se(:,:,17),                                               &
         noag_grow, noag_nongrow, nononag, slai,                               &
         eb(:,:,1), eb(:,:,2), eb(:,:,3), eb(:,:,4), eb(:,:,5),                &
         eb(:,:,6), eb(:,:,7), eb(:,:,8), eb(:,:,9), eb(:,:,10),               &
         eb(:,:,11), eb(:,:,12), eb(:,:,13), eb(:,:,14), eb(:,:,15), eb(:,:,16), &
         eb(:,:,17), eb(:,:,18),                                               &
         1, nx + 1, 1, ny + 1, 1, nz + 1, 1, nx, 1, ny, 1, nz, 1, nx, 1, ny, 1, nz)
    do n = 1, nout
      call oracle_put('ebio_' // trim(out_names(n)), eb(:, :, n))
    end do
    call add_biogenics(1, dts(c), dz8w, config_flags, rho_phy, chem,           &
         e_bio, ne_area,                                                        &
         eb(:,:,1), eb(:,:,2), eb(:,:,3), eb(:,:,4), eb(:,:,5),                 &
         eb(:,:,6), eb(:,:,7), eb(:,:,8), eb(:,:,9), eb(:,:,10),                &
         eb(:,:,11), eb(:,:,12), eb(:,:,13), eb(:,:,14), eb(:,:,15), eb(:,:,16), &
         eb(:,:,17), eb(:,:,18),                                                &
         1, nx + 1, 1, ny + 1, 1, nz + 1, 1, nx, 1, ny, 1, nz, 1, nx, 1, ny, 1, nz)
    call pick(chem); call oracle_put('chem_step1', sel)
    call add_biogenics(1, dts(c), dz8w, config_flags, rho_phy, chem,           &
         e_bio, ne_area,                                                        &
         eb(:,:,1), eb(:,:,2), eb(:,:,3), eb(:,:,4), eb(:,:,5),                 &
         eb(:,:,6), eb(:,:,7), eb(:,:,8), eb(:,:,9), eb(:,:,10),                &
         eb(:,:,11), eb(:,:,12), eb(:,:,13), eb(:,:,14), eb(:,:,15), eb(:,:,16), &
         eb(:,:,17), eb(:,:,18),                                                &
         1, nx + 1, 1, ny + 1, 1, nz + 1, 1, nx, 1, ny, 1, nz, 1, nx, 1, ny, 1, nz)
    call pick(chem); call oracle_put('chem_step2', sel)
    iflag = 1
    if (any(transfer(chem(:, 2, :, :), 1, nx * ny * num_chem) /=              &
            transfer(chem_in(:, 2, :, :), 1, nx * ny * num_chem))) iflag = 0
    call oracle_put('upper_unchanged', iflag)
    iflag = 1
    do n = 1, num_chem
      if (in_rows(n)) cycle
      if (any(transfer(chem(:, 1, :, n), 1, nx * ny) /=                       &
              transfer(chem_in(:, 1, :, n), 1, nx * ny))) iflag = 0
    end do
    call oracle_put('rest_unchanged', iflag)
    call oracle_close()
  end do

contains

  ! The lowest level of the ROWS rows of a chem array, as (nx, ny, nrows).
  subroutine pick(a)
    real, intent(in) :: a(nx, nz, ny, num_chem)
    integer :: r
    do r = 1, nrows
      sel(:, :, r) = a(:, 1, :, rows(r))
    end do
  end subroutine pick

  ! bio_emissions_beis314:151, gmtp = curr_secs/3600._8 assigned to a REAL.
  real function curr_secs_hours(s)
    real(8), intent(in) :: s
    curr_secs_hours = s / 3600._8
  end function curr_secs_hours

  ! A 64-bit linear congruential generator (Knuth's MMIX constants), top 24
  ! bits as a real in [0, 1): deterministic on every compiler.
  real function draw()
    seed = seed * 6364136223846793005_8 + 1442695040888963407_8
    draw = real(ishft(seed, -40)) / 16777216.
  end function draw
end program run_beis
