! WRF-Chem's MEGAN v2.04 biogenic emissions (bio_emiss_opt = 3, MEGAN2) for
! RADM2SORG on 24 x 10 columns of 2 levels, in emissions_driver's order
! (chem/emissions_driver.F:940-974): bio_emissions_megan2
! (chem/module_bioemi_megan2.F) fills e_bio and the mebio_* diagnostics, then
! add_biogenics (chem/module_emissions_anthropogenics.F:274-446, case MEGAN2)
! adds e_bio to the lowest level.  Here add_biogenics runs twice on the same
! e_bio, as two steps between stepbioe steps would.
!
! Six cases vary julday, current_month (case 2 has month 1, so the previous
! month is 12), gmt, curr_secs (real(8), fractional), dtstep and ktau.  Each
! column draws T2 (190-330 K: below the 200 K message and above the 315 K
! clamp), swdown (0-1200 W m-2, a quarter of them 0), the lowest level's
! p_phy, rho_phy and dz8w, xlat (-80..80), xlong (-180..180, so GAMMA_P's
! HOUR < 0 branch runs), msebio_isop (0-10000, an eighth of them 0), the four
! PFT percentages and the monthly mlai/mtsa/mswdown.  Column i takes GAMMA_A's
! branch mod(i,3): 0 LAIp = LAIc, 1 LAIp > LAIc, 2 LAIp < LAIc.
!
! Written per case: every input; e_bio and chem (lowest level) for the RADM2
! rows MEGAN's RADM2 branch can touch (ROWS below, the if-chain's order,
! chem/module_bioemi_megan2.F:1080-1145) as (nx, ny, nrows); the mebio_*
! diagnostics; and three flags, each 1 when it holds word for word:
! ebio_rest_zero (every other e_bio slot is +0.0), upper_unchanged (level 2
! of every chem row equals chem_in after both adds), rest_unchanged (the
! lowest level of every row not in ROWS equals chem_in after both adds).
! A "tables" case writes module_data_megan2's tables and, after
! get_megan2radm2_table, module_data_mgn2mech's RADM2 map.
program run_megan
  use oracle_io
  use module_state_description
  use module_configure
  use module_data_megan2
  use module_data_mgn2mech
  use module_bioemi_megan2, only: bio_emissions_megan2
  use module_emissions_anthropogenics, only: add_biogenics
  implicit none
  integer, parameter :: nx = 24, ny = 10, nz = 2, ncase = 6
  integer, parameter :: ne_area = num_chem, nrows = 15, nebio = 60
  integer, parameter :: juldays(ncase) = (/ 180, 15, 200, 330, 59, 365 /)
  integer, parameter :: months(ncase) = (/ 6, 1, 7, 11, 2, 12 /)
  integer, parameter :: ktaus(ncase) = (/ 1, 7, 3, 2, 5, 10 /)
  real, parameter :: gmts(ncase) = (/ 0., 6.5, 12., 18., 23.75, 23.75 /)
  real, parameter :: dts(ncase) = (/ 60., 30., 90., 120., 45., 20. /)
  real(8), parameter :: secs(ncase) = (/ 0._8, 3725.25_8, 43199.5_8,  &
                                         1800.125_8, 7200.75_8, 86399.5_8 /)
  integer, parameter :: rows(nrows) = (/ p_iso, p_oli, p_hc3, p_olt, p_ket,  &
       p_ald, p_hcho, p_eth, p_ora2, p_co, p_no, p_ol2, p_hc5, p_hc8, p_ora1 /)
  real :: chem(nx, nz, ny, num_chem), chem_in(nx, nz, ny, num_chem)
  real, dimension(nx, nz, ny) :: p_phy, rho_phy, dz8w
  real :: e_bio(nx, ny, ne_area), efmegan(nx, ny, n_spca_spc)
  real :: eb(nx, ny, nebio), sel(nx, ny, nrows)
  real, dimension(nx, ny) :: t2, swdown, xlat, xlong, msebio_isop,          &
       pftp_bt, pftp_nt, pftp_sb, pftp_hb, mebio_isop, mebio_apin,          &
       mebio_bpin, mebio_bcar, mebio_acet, mebio_mbo, mebio_no, zero2
  real, dimension(nx, ny, 12) :: mlai, mtsa, mswdown
  integer :: i, j, k, n, c, m, prev, iflag
  integer(8) :: seed
  logical :: in_rows(num_chem)
  type(grid_config_rec_type) :: config_flags
  character(len=1024) :: root
  character(len=32) :: name

  call oracle_root(root)
  config_flags%chem_opt = radm2sorg
  config_flags%bio_emiss_opt = megan2
  seed = 20261226_8
  zero2 = 0.
  in_rows = .false.
  in_rows(rows) = .true.
  do c = 1, ncase
    prev = months(c) - 1
    if (prev < 1) prev = 12
    do j = 1, ny
      do i = 1, nx
        t2(i, j) = 190. + 140. * draw()
        swdown(i, j) = 1200. * draw()
        if (draw() < .25) swdown(i, j) = 0.
        xlat(i, j) = 160. * draw() - 80.
        xlong(i, j) = 360. * draw() - 180.
        msebio_isop(i, j) = 10000. * draw()
        if (draw() < .125) msebio_isop(i, j) = 0.
        pftp_bt(i, j) = 100. * draw(); pftp_nt(i, j) = 100. * draw()
        pftp_sb(i, j) = 100. * draw(); pftp_hb(i, j) = 100. * draw()
        do m = 1, 12
          mlai(i, j, m) = 7. * draw()
          mtsa(i, j, m) = 250. + 70. * draw()
          mswdown(i, j, m) = 400. * draw()
        end do
        select case (mod(i, 3))
        case (0)
          mlai(i, j, prev) = mlai(i, j, months(c))
        case (1)
          mlai(i, j, prev) = mlai(i, j, months(c)) + .1 + 2. * draw()
        case (2)
          mlai(i, j, months(c)) = mlai(i, j, prev) + .1 + 2. * draw()
        end select
        do k = 1, nz
          p_phy(i, k, j) = (55000. + 48500. * draw()) * (1. - .05 * real(k - 1))
          rho_phy(i, k, j) = p_phy(i, k, j) / (287.04 * (240. + 70. * draw()))
          dz8w(i, k, j) = 15. + 75. * draw()
          chem(i, k, j, 1) = 0.
          do n = param_first_scalar, num_chem
            chem(i, k, j, n) = 1.e-3 * draw()
          end do
        end do
      end do
    end do
    chem_in = chem
    e_bio = 0.
    eb = 0.
    efmegan = 0.
    write(name, '(A,I0)') 'case', c
    call oracle_open(trim(name))
    call oracle_put('julday', juldays(c)); call oracle_put('month', months(c))
    call oracle_put('gmt', gmts(c)); call oracle_put('curr_secs', secs(c))
    call oracle_put('dtstep', dts(c)); call oracle_put('ktau', ktaus(c))
    call oracle_put('t2', t2); call oracle_put('swdown', swdown)
    call oracle_put('p_phy', p_phy(:, 1, :)); call oracle_put('rho_phy', rho_phy(:, 1, :))
    call oracle_put('dz8w', dz8w(:, 1, :))
    call oracle_put('xlat', xlat); call oracle_put('xlong', xlong)
    call oracle_put('msebio_isop', msebio_isop)
    call oracle_put('pftp_bt', pftp_bt); call oracle_put('pftp_nt', pftp_nt)
    call oracle_put('pftp_sb', pftp_sb); call oracle_put('pftp_hb', pftp_hb)
    call oracle_put('mlai', mlai); call oracle_put('mtsa', mtsa)
    call oracle_put('mswdown', mswdown)
    call oracle_put('rows', rows)
    call pick(chem_in); call oracle_put('chem_in', sel)
    call bio_emissions_megan2(1, config_flags, ktaus(c), dts(c),               &
         secs(c), juldays(c), gmts(c), xlat, xlong, p_phy, rho_phy, dz8w,      &
         chem, ne_area,                                                        &
         months(c),                                                            &
         t2, swdown,                                                           &
         n_spca_spc, efmegan, msebio_isop,                                     &
         mlai,                                                                 &
         pftp_bt, pftp_nt, pftp_sb, pftp_hb,                                   &
         mtsa,                                                                 &
         mswdown,                                                              &
         mebio_isop, mebio_apin, mebio_bpin, mebio_bcar,                       &
         mebio_acet, mebio_mbo, mebio_no,                                      &
         eb(:,:,1), eb(:,:,2), eb(:,:,3), eb(:,:,4),                           &
         eb(:,:,5), eb(:,:,6), eb(:,:,7), eb(:,:,8), eb(:,:,9),                &
         eb(:,:,10), eb(:,:,11), eb(:,:,12), eb(:,:,13), eb(:,:,14),           &
         eb(:,:,15), eb(:,:,16), eb(:,:,17), eb(:,:,18), eb(:,:,19),           &
         eb(:,:,20), eb(:,:,21), eb(:,:,22), eb(:,:,23), eb(:,:,24),           &
         eb(:,:,25), eb(:,:,26), eb(:,:,27), eb(:,:,28), eb(:,:,29), eb(:,:,30), &
         eb(:,:,31), eb(:,:,32),                                               &
         eb(:,:,33), eb(:,:,34), eb(:,:,35), eb(:,:,36),                       &
         eb(:,:,37), eb(:,:,38), eb(:,:,39), eb(:,:,40),                       &
         eb(:,:,41),                                                           &
         eb(:,:,42), eb(:,:,43), eb(:,:,44), eb(:,:,45),                       &
         eb(:,:,46), eb(:,:,47), eb(:,:,48), eb(:,:,49), eb(:,:,50),           &
         eb(:,:,51), eb(:,:,52), eb(:,:,53), eb(:,:,54),                       &
         eb(:,:,55), eb(:,:,56), eb(:,:,57), eb(:,:,58),                       &
         eb(:,:,59), eb(:,:,60),                                               &
         e_bio,                                                                &
         1, nx + 1, 1, ny + 1, 1, nz + 1, 1, nx, 1, ny, 1, nz, 1, nx, 1, ny, 1, nz)
    do n = 1, nrows
      sel(:, :, n) = e_bio(:, :, rows(n) - 1)
    end do
    call oracle_put('e_bio', sel)
    iflag = 1
    do n = 1, ne_area
      if (n + 1 <= num_chem) then
        if (in_rows(n + 1)) cycle
      end if
      if (any(transfer(e_bio(:, :, n), 1, nx * ny) /= 0)) iflag = 0
    end do
    call oracle_put('ebio_rest_zero', iflag)
    call oracle_put('mebio_isop', mebio_isop); call oracle_put('mebio_apin', mebio_apin)
    call oracle_put('mebio_bpin', mebio_bpin); call oracle_put('mebio_bcar', mebio_bcar)
    call oracle_put('mebio_acet', mebio_acet); call oracle_put('mebio_mbo', mebio_mbo)
    call oracle_put('mebio_no', mebio_no)
    call add_biogenics(1, dts(c), dz8w, config_flags, rho_phy, chem,           &
         e_bio, ne_area,                                                        &
         zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2,         &
         zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2,         &
         1, nx + 1, 1, ny + 1, 1, nz + 1, 1, nx, 1, ny, 1, nz, 1, nx, 1, ny, 1, nz)
    call pick(chem); call oracle_put('chem_step1', sel)
    call add_biogenics(1, dts(c), dz8w, config_flags, rho_phy, chem,           &
         e_bio, ne_area,                                                        &
         zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2,         &
         zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2, zero2,         &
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

  call oracle_open('tables')
  call oracle_put('n_spca_spc', n_spca_spc)
  call oracle_put('mg20_map', mg20_map)
  call oracle_put('spca_mwt', spca_mwt)
  call oracle_put('ef', ef)
  call oracle_put('ef_frac', ef_frac)
  call oracle_put('tdf_prm', tdf_prm)
  call oracle_put('ldf_fct', ldf_fct)
  call oracle_put('rho_fct', rho_fct)
  call oracle_put('anew', anew); call oracle_put('agro', agro)
  call oracle_put('amat', amat); call oracle_put('aold', aold)
  call get_megan2radm2_table
  call oracle_put('p_of_megan2radm2', p_of_megan2radm2)
  call oracle_put('p_of_radm2', p_of_radm2)
  call oracle_put('radm2_per_megan', radm2_per_megan)
  call oracle_close()

contains

  ! The lowest level of the ROWS rows of a chem array, as (nx, ny, nrows).
  subroutine pick(a)
    real, intent(in) :: a(nx, nz, ny, num_chem)
    integer :: r
    do r = 1, nrows
      sel(:, :, r) = a(:, 1, :, rows(r))
    end do
  end subroutine pick

  ! A 64-bit linear congruential generator (Knuth's MMIX constants), top 24
  ! bits as a real in [0, 1): deterministic on every compiler.
  real function draw()
    seed = seed * 6364136223846793005_8 + 1442695040888963407_8
    draw = real(ishft(seed, -40)) / 16777216.
  end function draw
end program run_megan
