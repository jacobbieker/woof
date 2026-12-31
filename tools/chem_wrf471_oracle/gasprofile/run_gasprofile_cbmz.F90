! WRF-Chem's idealized background gas profile for chem_opt = 7 (CBMZ_MOSAIC_4BIN) with chem_in_opt = 0, from
! chem/module_input_chem_data.F (identical in v4.7.1 and v4.8.1): setup_gasprofile_map_cbmz's iref / fracref,
! make_chem_profile's per-gas profiles with CBM-Z's PAR built from ALD, HC3/HC5/HC8, KET, OLI, OLT and ORA2.
!
! tables     iref, fracref (1:60) and numgas (get_last_gas = p_isopo2) for chem_opt 7.
! ic_c7_nz<n> real.exe's input_chem_profile on run_gasprofile.F90's 6 x 2 grids, n = 20 and 44.
! mk_c7      make_chem_profile on run_gasprofile.F90's hand-picked mass heights.
program run_gasprofile_cbmz
  use oracle_io
  use module_domain
  use module_data_sorgam, only: grav
  use module_chem_share, only: get_last_gas
  use module_input_chem_data
  implicit none
  integer, parameter :: nx = 6, ny = 2, nlev = 5
  integer, parameter :: nzs(nlev) = (/ 1, 3, 20, 44, 60 /)
  real, parameter :: surf(nx * ny) = (/ -30., 0., 15., 250., 1500., 4500., &
                                        0., 42.5, 120., 800., 2600., 3300. /)
  real, parameter :: tops(nx * ny) = (/ 300., 20000., 18500., 26000., 32000., 21000., &
                                        9000., 18543., 30000., 15000., 25000., 27500. /)
  real :: zm(400), bvals(400, 42, 2)
  integer :: nzm, l, o, n, opts(2) = (/ radm2, radm2sorg /)
  character(len=1024) :: root
  character(len=32) :: label
  type(domain) :: grid

  call oracle_root(root)
  call set_package(cbmz_mosaic_4bin)
  n = get_last_gas(cbmz_mosaic_4bin)
  call setup_gasprofile_maps(cbmz_mosaic_4bin, n)
  call oracle_open('tables_c7')
  call oracle_put('iref', iref(1:60))
  call oracle_put('fracref', fracref(1:60))
  call oracle_put('numgas', n)
  call oracle_close()
  call run_ic(cbmz_mosaic_4bin, 20, gas_ic_default, 'ic_c7_nz20')
  call run_ic(cbmz_mosaic_4bin, 44, gas_ic_default, 'ic_c7_nz44')
  call edge_heights(zm, nzm)
  call run_mk(cbmz_mosaic_4bin, 'mk_c7')

contains

  subroutine run_ic(chem_opt, nz, gas_ic_opt, case)
    integer, intent(in) :: chem_opt, nz, gas_ic_opt
    character(len=*), intent(in) :: case
    integer :: i, j, k, c, kde
    real :: zf, frac
    kde = nz + 1
    call set_package(chem_opt)
    grid%chem_opt = chem_opt
    grid%gas_ic_opt = gas_ic_opt
    ! ids..kpe: domain, memory and patch all 1:nx, 1:kde, 1:ny.
    grid%dims = (/ 1, nx + 1, 1, ny + 1, 1, kde, 1, nx, 1, ny, 1, kde, &
                   1, nx, 1, ny, 1, kde /)
    if (associated(grid%ph_1)) deallocate(grid%ph_1, grid%phb, grid%chem)
    allocate(grid%ph_1(nx, kde, ny), grid%phb(nx, kde, ny), grid%chem(nx, kde, ny, num_chem))
    do j = 1, ny
      do i = 1, nx
        c = i + (j - 1) * nx
        do k = 1, kde
          frac = real(k - 1) / real(nz)
          zf = surf(c) + (tops(c) - surf(c)) * frac * sqrt(frac)
          grid%phb(i, k, j) = 9.81 * zf
          grid%ph_1(i, k, j) = real(mod(7 * c + 3 * k, 11) - 5) * 0.37
        end do
      end do
    end do
    grid%chem = -7.
    call input_chem_profile(grid)
    call oracle_open(case)
    call oracle_put('chem_opt', chem_opt)
    call oracle_put('gas_ic_opt', gas_ic_opt)
    call oracle_put('ph_1', grid%ph_1)
    call oracle_put('phb', grid%phb)
    call oracle_put('chem', grid%chem)
    call oracle_close()
  end subroutine run_ic

  subroutine edge_heights(z, n)
    real, intent(out) :: z(:)
    integer, intent(out) :: n
    real :: zp, zq
    integer :: k
    n = 0
    call add_z(z, n, -500.); call add_z(z, n, -1.e-3); call add_z(z, n, 0.); call add_z(z, n, 1.)
    do k = 1, kx
      zp = 0.5 * (zfa(k) + zfa(k + 1))
      call add_z(z, n, nearest(zp, -1.)); call add_z(z, n, zp); call add_z(z, n, nearest(zp, 1.))
      if (k < kx) then
        zq = 0.5 * (zfa(k + 1) + zfa(k + 2))
        call add_z(z, n, 0.5 * (zp + zq)); call add_z(z, n, zp + 0.1 * (zq - zp))
      end if
    end do
    call add_z(z, n, 18500.5); call add_z(z, n, 21000.); call add_z(z, n, 35000.); call add_z(z, n, 1.e5)
  end subroutine edge_heights

  subroutine add_z(z, n, v)
    real, intent(inout) :: z(:)
    integer, intent(inout) :: n
    real, intent(in) :: v
    n = n + 1
    z(n) = v
  end subroutine add_z

  subroutine run_mk(chem_opt, case)
    integer, intent(in) :: chem_opt
    character(len=*), intent(in) :: case
    real, allocatable :: zg(:, :, :), ch(:, :, :, :)
    integer :: numgas
    call set_package(chem_opt)
    numgas = get_last_gas(chem_opt)
    call setup_gasprofile_maps(chem_opt, numgas)
    allocate(zg(nzm, 1, 1), ch(nzm, 1, 1, num_chem))
    zg(:, 1, 1) = zm(1:nzm)
    ch = -7.
    call make_chem_profile(1, nzm, 1, 1, 1, 1, num_chem, numgas, chem_opt, zg, ch)
    call oracle_open(case)
    call oracle_put('chem_opt', chem_opt)
    call oracle_put('z', zg)
    call oracle_put('chem', ch)
    call oracle_close()
  end subroutine run_mk

end program run_gasprofile_cbmz
